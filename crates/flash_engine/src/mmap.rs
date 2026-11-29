//! Zero-dependency read-only OS memory mapping (`mmap` / `CreateFileMappingW`)
//! with 64-byte base alignment verification for `.fln` zero-copy execution.

use std::io;
use std::path::Path;
use std::slice;

pub struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    file_handle: isize,
    #[cfg(windows)]
    map_handle: isize,
}

unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

#[cfg(windows)]
mod win_ffi {
    pub type Handle = isize;
    pub const INVALID_HANDLE_VALUE: Handle = -1;
    pub const GENERIC_READ: u32 = 0x8000_0000;
    pub const FILE_SHARE_READ: u32 = 0x0000_0001;
    pub const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    pub const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    pub const OPEN_EXISTING: u32 = 3;
    pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const core::ffi::c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: Handle,
        ) -> Handle;

        pub fn GetFileSizeEx(hFile: Handle, lpFileSize: *mut i64) -> i32;

        pub fn CreateFileMappingW(
            hFile: Handle,
            lpFileMappingAttributes: *const core::ffi::c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> Handle;

        pub fn MapViewOfFile(
            hFileMappingObject: Handle,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *const u8;

        pub fn UnmapViewOfFile(lpBaseAddress: *const u8) -> i32;
        pub fn CloseHandle(hObject: Handle) -> i32;
    }
}

#[cfg(unix)]
mod unix_ffi {
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;

    extern "C" {
        pub fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        pub fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    }
}

impl ReadOnlyMmap {
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            use win_ffi::*;

            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);

            unsafe {
                let file_handle = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    core::ptr::null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    0,
                );
                if file_handle == INVALID_HANDLE_VALUE {
                    return Err(io::Error::last_os_error());
                }

                let mut file_size: i64 = 0;
                if GetFileSizeEx(file_handle, &mut file_size) == 0 {
                    let err = io::Error::last_os_error();
                    CloseHandle(file_handle);
                    return Err(err);
                }
                if file_size <= 0 {
                    CloseHandle(file_handle);
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Cannot mmap empty .fln file",
                    ));
                }
                let len = file_size as usize;

                let map_handle = CreateFileMappingW(
                    file_handle,
                    core::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    core::ptr::null(),
                );
                if map_handle == 0 {
                    let err = io::Error::last_os_error();
                    CloseHandle(file_handle);
                    return Err(err);
                }

                let ptr = MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, len);
                if ptr.is_null() {
                    let err = io::Error::last_os_error();
                    CloseHandle(map_handle);
                    CloseHandle(file_handle);
                    return Err(err);
                }

                // OS page mappings are 4KB/64KB aligned (>= 64-byte cache-line aligned).
                debug_assert_eq!((ptr as usize) & 63, 0);

                Ok(Self {
                    ptr,
                    len,
                    file_handle,
                    map_handle,
                })
            }
        }

        #[cfg(unix)]
        {
            use std::fs::File;
            use std::os::unix::io::AsRawFd;
            use unix_ffi::*;

            let file = File::open(path)?;
            let meta = file.metadata()?;
            let len = meta.len() as usize;
            if len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cannot mmap empty .fln file",
                ));
            }
            unsafe {
                let raw = mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                );
                if (raw as isize) == -1 || raw.is_null() {
                    return Err(io::Error::last_os_error());
                }
                Ok(Self {
                    ptr: raw as *const u8,
                    len,
                })
            }
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn base_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.ptr.is_null() {
                win_ffi::UnmapViewOfFile(self.ptr);
            }
            if self.map_handle != 0 {
                win_ffi::CloseHandle(self.map_handle);
            }
            if self.file_handle != 0 && self.file_handle != win_ffi::INVALID_HANDLE_VALUE {
                win_ffi::CloseHandle(self.file_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            if !self.ptr.is_null() && self.len > 0 {
                unix_ffi::munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}
