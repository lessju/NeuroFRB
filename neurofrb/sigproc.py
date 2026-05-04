"""SIGPROC filterbank file reader.

Minimal pure-Python implementation that handles the header keys we need for
Northern Cross synthetic data: tsamp, tstart, fch1, foff, nchans, nbits,
nifs, source_name, telescope_id, machine_id, data_type. Supports 8-bit and
32-bit data; 16-bit could be added but Northern Cross synthetic files are
typically 8-bit.

Channel ordering: SIGPROC stores channels with index 0 at frequency fch1.
If foff > 0 the channels go up from fch1 (low to high frequency); if foff < 0
the channels go down from fch1 (high to low frequency). Our Instrument class
in this package uses the convention "channel 0 is at the top of the band",
so when foff > 0 we need to flip the channel axis on read. We do this once
at read time so the rest of the pipeline does not need to know which way the
file was written.
"""

from dataclasses import dataclass
import struct
import numpy as np


@dataclass
class SigprocHeader:
    """Parsed SIGPROC filterbank header."""
    tsamp: float           # sample interval in seconds
    tstart: float          # MJD of the first sample
    fch1: float            # frequency of channel 0 in MHz
    foff: float            # channel separation in MHz (sign indicates direction)
    nchans: int            # number of frequency channels
    nbits: int             # bits per sample
    nifs: int              # number of polarisations / IFs (we only handle nifs=1)
    source_name: str = ""
    telescope_id: int = 0
    machine_id: int = 0
    data_type: int = 1     # 1 = filterbank
    header_size: int = 0   # header size in bytes (computed during read)
    n_samples: int = 0     # total number of time samples (computed from file size)

    @property
    def f_top_mhz(self) -> float:
        """Highest channel frequency (top of band)."""
        if self.foff > 0:
            return self.fch1 + (self.nchans - 1) * self.foff
        return self.fch1

    @property
    def f_bot_mhz(self) -> float:
        """Lowest channel frequency (bottom of band)."""
        if self.foff > 0:
            return self.fch1
        return self.fch1 + (self.nchans - 1) * self.foff

    @property
    def bw_mhz(self) -> float:
        return abs(self.foff) * self.nchans

    @property
    def f_centre_mhz(self) -> float:
        return 0.5 * (self.f_top_mhz + self.f_bot_mhz)


def _read_string(fh) -> str:
    """SIGPROC strings are length-prefixed by a 4-byte little-endian int."""
    raw = fh.read(4)
    if len(raw) < 4:
        raise ValueError("Unexpected EOF while reading string length")
    n = struct.unpack("<i", raw)[0]
    if n < 0 or n > 4096:
        raise ValueError(f"Implausible string length {n} at offset {fh.tell() - 4}")
    return fh.read(n).decode("ascii", errors="replace")


def _read_int(fh) -> int:
    return struct.unpack("<i", fh.read(4))[0]


def _read_double(fh) -> float:
    return struct.unpack("<d", fh.read(8))[0]


def read_sigproc_header(path: str) -> SigprocHeader:
    """Parse a SIGPROC filterbank header. Does not read any sample data."""
    with open(path, "rb") as fh:
        first = _read_string(fh)
        if first != "HEADER_START":
            raise ValueError(f"File does not start with HEADER_START (got {first!r})")
        # Defaults; fill in as we encounter keys
        kwargs = dict(
            tsamp=0.0, tstart=0.0, fch1=0.0, foff=0.0,
            nchans=0, nbits=0, nifs=1,
            source_name="", telescope_id=0, machine_id=0, data_type=1,
        )
        while True:
            key = _read_string(fh)
            if key == "HEADER_END":
                break
            if key in ("tsamp", "tstart", "fch1", "foff",
                        "src_raj", "src_dej", "az_start", "za_start", "refdm",
                        "period"):
                val = _read_double(fh)
                if key in kwargs:
                    kwargs[key] = val
            elif key in ("nchans", "nbits", "nifs", "telescope_id", "machine_id",
                          "data_type", "barycentric", "pulsarcentric",
                          "nbeams", "ibeam", "nsamples"):
                val = _read_int(fh)
                if key in kwargs:
                    kwargs[key] = val
            elif key in ("source_name", "rawdatafile"):
                val = _read_string(fh)
                if key in kwargs:
                    kwargs[key] = val
            elif key == "FREQUENCY_START":
                # Variable-frequency block: not standard for filterbank files.
                # Skip until FREQUENCY_END.
                while True:
                    sub = _read_string(fh)
                    if sub == "FREQUENCY_END":
                        break
            else:
                # Unknown key: try to skip a double (most common); if that
                # fails the file is unrecoverable.
                try:
                    _read_double(fh)
                except Exception:
                    raise ValueError(f"Unknown SIGPROC key {key!r} at offset {fh.tell()}")
        header_size = fh.tell()

    if kwargs["nchans"] <= 0 or kwargs["nbits"] <= 0:
        raise ValueError("Header missing nchans or nbits")
    if kwargs["nifs"] != 1:
        raise ValueError(f"This reader handles nifs=1 only; got {kwargs['nifs']}")

    # Compute total sample count from file size
    import os
    total_size = os.path.getsize(path)
    bytes_per_sample = (kwargs["nbits"] // 8) * kwargs["nchans"]
    if bytes_per_sample == 0:
        raise ValueError(f"Unsupported nbits={kwargs['nbits']}")
    n_samples = (total_size - header_size) // bytes_per_sample

    return SigprocHeader(
        header_size=header_size, n_samples=int(n_samples), **kwargs,
    )


class SigprocReader:
    """Streaming reader for SIGPROC filterbank files.

    Yields chunks of shape (n_chans, chunk_samples) with channels in
    descending-frequency order (channel 0 at top of band) regardless of the
    file's foff sign. Output dtype is float32 for downstream encoder
    compatibility.
    """

    def __init__(self, path: str, dtype_out=np.float32):
        self.path = path
        self.header = read_sigproc_header(path)
        self.dtype_out = dtype_out
        if self.header.nbits == 8:
            self._raw_dtype = np.uint8
        elif self.header.nbits == 32:
            self._raw_dtype = np.float32
        elif self.header.nbits == 16:
            self._raw_dtype = np.uint16
        else:
            raise ValueError(f"Unsupported nbits={self.header.nbits}")
        self._bytes_per_sample = (
            (self.header.nbits // 8) * self.header.nchans
        )
        # Whether we need to flip the channel axis to put top-of-band at idx 0
        self._flip_channels = self.header.foff > 0

    def total_samples(self) -> int:
        return self.header.n_samples

    def read_chunk(self, sample_start: int, n_samples: int) -> np.ndarray:
        """Read n_samples time samples starting from sample_start.

        Returns array of shape (n_chans, n_samples) in float32 with channel 0
        at top of band. n_samples may be silently truncated at end-of-file.
        """
        if sample_start < 0:
            raise ValueError("sample_start must be non-negative")
        max_n = self.header.n_samples - sample_start
        if max_n <= 0:
            return np.zeros((self.header.nchans, 0), dtype=self.dtype_out)
        n = min(n_samples, max_n)
        offset = self.header.header_size + sample_start * self._bytes_per_sample
        with open(self.path, "rb") as fh:
            fh.seek(offset)
            raw = np.fromfile(fh, dtype=self._raw_dtype,
                                count=n * self.header.nchans)
        if raw.size != n * self.header.nchans:
            n_actual = raw.size // self.header.nchans
            raw = raw[: n_actual * self.header.nchans]
            n = n_actual
        # SIGPROC layout: time-major (each sample contains nchans channels).
        # Reshape to (n_samples, n_chans) then transpose.
        spec = raw.reshape(n, self.header.nchans).T.astype(self.dtype_out)
        if self._flip_channels:
            spec = spec[::-1].copy()
        return spec

    def iter_chunks(
        self, chunk_samples: int, overlap_samples: int = 0,
    ):
        """Yield (sample_start, spec) pairs covering the file.

        Each yielded chunk has shape (n_chans, chunk_samples) except possibly
        the last. Consecutive chunks overlap by overlap_samples samples; the
        unique (non-overlapping) portion of each chunk is
        chunk_samples - overlap_samples samples long, except for the first
        chunk which contributes its full length as unique.

        sample_start is the file-sample-index of the first sample in the
        chunk, useful for converting in-chunk candidate times to file-relative
        times.
        """
        if chunk_samples <= overlap_samples:
            raise ValueError("chunk_samples must exceed overlap_samples")
        stride = chunk_samples - overlap_samples
        sample_start = 0
        while sample_start < self.header.n_samples:
            spec = self.read_chunk(sample_start, chunk_samples)
            if spec.shape[1] == 0:
                break
            yield sample_start, spec
            if spec.shape[1] < chunk_samples:
                # Reached end of file
                break
            sample_start += stride
