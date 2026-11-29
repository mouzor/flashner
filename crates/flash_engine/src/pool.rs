//! Zero-dependency bounded-stack worker pool (`EnginePool`).
//!
//! Each worker thread is spawned with a 512 KB OS stack and owns one pre-allocated
//! `Box<ThreadWorkspace>` (<= 512 KB) for its lifetime, avoiding per-call allocations.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::layers::ThreadWorkspace;

type TaskFn = dyn Fn(usize, &mut ThreadWorkspace) + Sync;

struct SharedPoolState {
    shutdown: AtomicBool,
    job_epoch: AtomicUsize,
    next_item: AtomicUsize,
    total_items: AtomicUsize,
    active_workers: AtomicUsize,
    task_ptr: AtomicUsize,
    wake_mu: Mutex<usize>,
    wake_cv: Condvar,
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

#[repr(C)]
struct FatTaskPtr {
    func: *const TaskFn,
}

unsafe impl Send for FatTaskPtr {}
unsafe impl Sync for FatTaskPtr {}

pub struct EnginePool {
    num_threads: usize,
    main_ws: Mutex<Box<ThreadWorkspace>>,
    shared: Arc<SharedPoolState>,
    slot_box: Mutex<Box<FatTaskPtr>>,
    handles: Vec<JoinHandle<()>>,
}

impl EnginePool {
    pub fn new(num_threads: usize) -> Self {
        let eff_threads = num_threads.max(1);
        let main_ws = Mutex::new(ThreadWorkspace::new_boxed());

        let slot_box = Box::new(FatTaskPtr {
            func: unsafe { core::mem::transmute::<[usize; 2], *const TaskFn>([0usize, 0usize]) },
        });
        let slot_addr = (&*slot_box as *const FatTaskPtr) as usize;

        let shared = Arc::new(SharedPoolState {
            shutdown: AtomicBool::new(false),
            job_epoch: AtomicUsize::new(0),
            next_item: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            task_ptr: AtomicUsize::new(slot_addr),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(true),
            done_cv: Condvar::new(),
        });

        let mut handles = Vec::new();
        if eff_threads > 1 {
            handles.reserve(eff_threads - 1);
            for worker_id in 1..eff_threads {
                let st = Arc::clone(&shared);
                let h = thread::Builder::new()
                    .name(format!("flash-w{worker_id}"))
                    .stack_size(512 * 1024)
                    .spawn(move || {
                        let mut ws = ThreadWorkspace::new_boxed();
                        let mut seen_epoch = 0usize;
                        loop {
                            let mut cur_ep = st.job_epoch.load(Ordering::Acquire);
                            if cur_ep == seen_epoch {
                                for _ in 0..256 {
                                    if st.shutdown.load(Ordering::Relaxed) {
                                        return;
                                    }
                                    cur_ep = st.job_epoch.load(Ordering::Acquire);
                                    if cur_ep != seen_epoch {
                                        break;
                                    }
                                    core::hint::spin_loop();
                                }
                            }
                            if cur_ep == seen_epoch {
                                let mut g = st.wake_mu.lock().unwrap();
                                while *g == seen_epoch && !st.shutdown.load(Ordering::Acquire) {
                                    g = st.wake_cv.wait(g).unwrap();
                                }
                                if st.shutdown.load(Ordering::Acquire) {
                                    return;
                                }
                                cur_ep = *g;
                            }
                            seen_epoch = cur_ep;

                            let fat_ptr = st.task_ptr.load(Ordering::Acquire) as *const FatTaskPtr;
                            let f_ref: &TaskFn = unsafe { &*(*fat_ptr).func };
                            let total = st.total_items.load(Ordering::Acquire);
                            loop {
                                let idx = st.next_item.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    break;
                                }
                                f_ref(idx, &mut ws);
                            }

                            if st.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let mut dg = st.done_mu.lock().unwrap();
                                *dg = true;
                                st.done_cv.notify_one();
                            }
                        }
                    })
                    .expect("Failed to spawn FlashEngine worker thread");
                handles.push(h);
            }
        }

        Self {
            num_threads: eff_threads,
            main_ws,
            shared,
            slot_box: Mutex::new(slot_box),
            handles,
        }
    }

    #[inline(always)]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute a single-thread operation using the pre-allocated main `ThreadWorkspace`.
    #[inline]
    pub fn with_single_ws<R>(&self, f: impl FnOnce(&mut ThreadWorkspace) -> R) -> R {
        let mut ws = self.main_ws.lock().unwrap();
        f(&mut ws)
    }

    /// Execute `0..total_items` in parallel across all `num_threads` workers (caller acts as worker 0).
    pub fn parallel_for(
        &self,
        total_items: usize,
        body: &(dyn Fn(usize, &mut ThreadWorkspace) + Sync),
    ) {
        if total_items == 0 {
            return;
        }
        if total_items == 1 || self.num_threads <= 1 {
            let mut ws = self.main_ws.lock().unwrap();
            for i in 0..total_items {
                body(i, &mut ws);
            }
            return;
        }

        let mut slot_guard = self.slot_box.lock().unwrap();
        let mut main_ws = self.main_ws.lock().unwrap();

        // Erase lifetime of `body` strictly for the synchronous scope of `parallel_for`.
        let raw_fn: *const TaskFn = unsafe {
            core::mem::transmute::<*const (dyn Fn(usize, &mut ThreadWorkspace) + Sync), *const TaskFn>(
                body as *const _,
            )
        };
        slot_guard.func = raw_fn;
        let slot_addr = (&**slot_guard as *const FatTaskPtr) as usize;
        self.shared.task_ptr.store(slot_addr, Ordering::Release);

        let helper_count = self.num_threads - 1;
        self.shared.next_item.store(0, Ordering::Release);
        self.shared
            .total_items
            .store(total_items, Ordering::Release);
        self.shared
            .active_workers
            .store(helper_count, Ordering::Release);
        {
            let mut dg = self.shared.done_mu.lock().unwrap();
            *dg = false;
        }

        {
            let mut wg = self.shared.wake_mu.lock().unwrap();
            let next_ep = wg.wrapping_add(1);
            *wg = next_ep;
            self.shared.job_epoch.store(next_ep, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }

        // Caller participates as worker 0.
        loop {
            let idx = self.shared.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= total_items {
                break;
            }
            body(idx, &mut main_ws);
        }

        while self.shared.active_workers.load(Ordering::Acquire) > 0 {
            let mut dg = self.shared.done_mu.lock().unwrap();
            while !*dg && self.shared.active_workers.load(Ordering::Acquire) > 0 {
                dg = self.shared.done_cv.wait(dg).unwrap();
            }
        }
    }
}

impl Drop for EnginePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut wg = self.shared.wake_mu.lock().unwrap();
            *wg = wg.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
