"""Binary reads shared by the disk-backed model loaders."""
import mmap
import os

READ_ONLY = os.O_RDONLY | getattr(os, "O_BINARY", 0)


def pread(fd: int, size: int, offset: int) -> bytes:
    """Read at a byte offset without moving a cursor shared by loader threads."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    # Windows has no os.pread. Map only the requested range, rounding the
    # start down to a legal mapping offset. A short read signals EOF.
    if size < 0 or offset < 0:
        raise ValueError("negative read size or offset")
    size = min(size, os.fstat(fd).st_size - offset)
    if size <= 0:
        return b""
    skip = offset % mmap.ALLOCATIONGRANULARITY
    with mmap.mmap(fd, skip + size, access=mmap.ACCESS_READ, offset=offset - skip) as view:
        return view[skip:]
