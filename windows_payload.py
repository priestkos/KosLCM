"""Windows creation and publication primitives for private payloads."""

from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
import msvcrt
import os
from contextlib import contextmanager
from pathlib import Path


class _Attributes(c.Structure):
    _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]


@contextmanager
def _user_sid():
    # Protect the DACL at creation, including when a configured folder already
    # exists with broad permissions. Never change the ACL of a shared parent.
    api = c.windll.advapi32
    kernel = c.windll.kernel32
    token = w.HANDLE()
    if not api.OpenProcessToken(w.HANDLE(-1), 0x0008, c.byref(token)):  # TOKEN_QUERY
        raise c.WinError()
    try:
        size = w.DWORD()
        api.GetTokenInformation(token, 1, None, 0, c.byref(size))  # TokenUser
        user = c.create_string_buffer(size.value)
        if not api.GetTokenInformation(token, 1, user, size, c.byref(size)):
            raise c.WinError()
        yield w.LPVOID.from_buffer(user)
    finally:
        kernel.CloseHandle(token)


def owned_by_user(fd: int) -> bool:
    api = c.windll.advapi32
    owner = w.LPVOID()
    descriptor = w.LPVOID()
    # Query the file handle that supplied the bytes, never reopen the name.
    error = api.GetSecurityInfo(
        w.HANDLE(msvcrt.get_osfhandle(fd)), 1, 1, c.byref(owner), None, None, None,
        c.byref(descriptor),
    )
    if error:
        raise c.WinError(error)
    try:
        with _user_sid() as user:
            return bool(owner and api.EqualSid(user, owner))
    finally:
        c.windll.kernel32.LocalFree(descriptor)


@contextmanager
def _private_attributes():
    api = c.windll.advapi32
    kernel = c.windll.kernel32
    sid = w.LPWSTR()
    descriptor = w.LPVOID()
    with _user_sid() as user:
        if not api.ConvertSidToStringSidW(user, c.byref(sid)):
            raise c.WinError()
    try:
        acl = f"D:P(A;OICI;FA;;;{sid.value})"
        if not api.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            acl, 1, c.byref(descriptor), None
        ):
            raise c.WinError()
        yield _Attributes(c.sizeof(_Attributes), descriptor, False)
    finally:
        kernel.LocalFree(descriptor)
        kernel.LocalFree(sid)


def create_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _private_attributes() as attrs:
        if not c.windll.kernel32.CreateDirectoryW(str(path), c.byref(attrs)):
            error = c.WinError()
            if error.winerror != 183 or not path.is_dir():  # ERROR_ALREADY_EXISTS
                raise error


def create_file(path: Path, flags: int) -> int:
    kernel = c.windll.kernel32
    create = kernel["CreateFileW"]
    create.restype = w.HANDLE
    with _private_attributes() as attrs:
        # GENERIC_READ | GENERIC_WRITE, CREATE_NEW, FILE_ATTRIBUTE_NORMAL
        handle = create(str(path), w.DWORD(0xC0000000), 0, c.byref(attrs), 1, 0x80, None)
        if handle == w.HANDLE(-1).value:
            raise c.WinError()
    try:
        return msvcrt.open_osfhandle(handle, flags & (os.O_BINARY | os.O_RDWR | os.O_WRONLY))
    except BaseException:
        kernel.CloseHandle(w.HANDLE(handle))
        raise


def replace(source: Path, target: Path) -> None:
    # MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH, same directory only.
    if not c.windll.kernel32.MoveFileExW(str(source), str(target), 0x1 | 0x8):
        raise c.WinError()