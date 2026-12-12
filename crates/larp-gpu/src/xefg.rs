//! Intel XeSS frame generation (`LARP_FRAME_GENERATOR=xess`, with the ordinary
//! `LARP_FRAME_GENERATION` setting: off, 2x to 4x within what the card offers) from
//! Intel's `libxess_fg.dll` and `libxell.dll` in `LARP_XESS_PATH` or the executable's xess folder. Unlike [`crate::dlssfg`], whose own pacer shows
//! the frames it generates, XeSS FG is a swap chain: Intel's proxy is made in place of ours ([`swap_chain`]) and
//! generates and paces the frames itself at each present. It needs Intel's latency library (XeLL) beside it, whose
//! markers carry each frame's present id.
//!
//! Each frame's inputs are the ones the upscaler's dispatch gives frame generation ([`crate::dlssfg::dispatched`]:
//! our copies of its depth and motion vectors, its jitter and motion-vector scale, the camera), tagged on the list
//! that copies the frame into the back buffer ([`tag`]), with the picture before the title's interface planes as the
//! HUD-less picture: the interface is kept out of the generated frames. Works with the layer's existing upscalers, not with the title's own (no dispatch of ours gives the inputs).
//!
//! Ported from MrEikka/jaxe (GPL-3.0, as larp), `crates/jaxe-gpu/src/xefg.rs`. While its swap chain presents,
//! FSR/DLSS frame generation ([`crate::dlssfg`]) and AMD's swap chain ([`crate::fsrfg`]) stay off: one generator.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4};
use windows::core::{GUID, Interface};

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
// xefg_swapchain.h, xefg_swapchain_d3d12.h, xell.h (XeSS SDK 3.0).
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RV_ONLY_NOW: u32 = 1;
const UI_MODE_BACKBUFFER_HUDLESS: u32 = 4;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(Handle, HWND, *const DXGI_SWAP_CHAIN_DESC1, *const c_void, *mut c_void, *mut c_void, *const InitParams) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    xell_destroy: unsafe extern "C" fn(Handle) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

/// The same count used by every other frame generator (interpolated pictures,
/// not the displayed multiplier). XeSS's maximum is three.
fn asked() -> u32 {
    crate::dlssfg::asked_count()
}

fn interpolated_count(asked: u32, supported: u32) -> u32 {
    asked.min(supported).min(3)
}

static FAILED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::interpolated_count;

    #[test]
    fn shared_multiplier_respects_the_device_limit_and_off() {
        assert_eq!(interpolated_count(0, 1), 0);
        assert_eq!(interpolated_count(1, 1), 1);
        assert_eq!(interpolated_count(5, 1), 1);
        assert_eq!(interpolated_count(2, 3), 2);
        assert_eq!(interpolated_count(3, 3), 3);
        assert_eq!(interpolated_count(5, 9), 3);
        assert_eq!(interpolated_count(3, 0), 0);
    }
}

/// The proxy is selected even with frame generation off at startup:
/// this lets the shared multiplier turn it on without replacing the chain.
pub(crate) fn on() -> bool {
    crate::dlssfg::xess_selected() && !FAILED.load(Relaxed)
}

/// Intel's swap chain presents in this run (made at the swap chain's creation). Read without [`RUNNING`]'s lock: the
/// presenting thread holds it through XeLL's wait ([`sleep`]), and other threads ask this each frame.
pub(crate) fn presents() -> bool {
    PRESENTS.load(Relaxed)
}

static PRESENTS: AtomicBool = AtomicBool::new(false);

/// The frames shown to each of the title's while XeSS FG generates now (0: not generating).
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// For the overlay: XeSS FG's version and the multiplier while it generates.
pub(crate) fn status() -> Option<(String, u32)> {
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    use std::os::windows::ffi::OsStrExt;
    let dir = if let Some(path) = std::env::var_os("LARP_XESS_PATH").filter(|p| !p.is_empty()) {
        std::path::PathBuf::from(path)
    } else {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let beside = exe.parent().ok_or("executable has no directory")?;
        [beside.join("xess"), beside.join("bin").join("xess")]
            .into_iter()
            .find(|p| p.join("libxell.dll").is_file() && p.join("libxess_fg.dll").is_file())
            .ok_or("no xess folder containing libxell.dll and libxess_fg.dll; set LARP_XESS_PATH")?
    };
    let dir = std::fs::canonicalize(dir).map_err(|e| format!("XeSS runtime directory: {e}"))?;
    let open = |name: &str| -> Result<_, String> {
        let path = dir.join(name);
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() { Err(format!("no {}", path.display())) } else { Ok(module) }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }.map(|f| f as usize).ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: room for the answer.
    if unsafe { get_version(&mut v) } == SUCCESS {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_sleep: f!(xell, c"xellSleep"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
        destroy: f!(fg, c"xefgSwapChainDestroy"),
        xell_destroy: f!(xell, c"xellDestroyContext"),
    })
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(why, "XeSS frame generation: not loaded; frames are presented as they are");
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

/// The running context: XeSS FG's and XeLL's, the present id both carry, the flags it was made with.
struct Running {
    fg: Handle,
    xell: Handle,
    id: u32,
    flags: u32,
    supported: u32,
    interpolated: u32,
    refused_count: Option<u32>,
    enabled: bool,
    tagged: bool,
    /// The frame id last given to `xellSleep`.
    slept: Option<u32>,
    meter: Meter,
}

/// What a log line every 5 s says of the presents through Intel's swap chain: the times between them, the pictures
/// shown, XeLL's waits, and the frames generation paused for (no inputs, or switched off and on again).
struct Meter {
    start: std::time::Instant,
    last: Option<std::time::Instant>,
    presents: u32,
    shown: u64,
    longest_ms: f32,
    over_50: u32,
    over_100: u32,
    untagged: u32,
    pauses: u32,
    sleep_ms: f64,
    sleep_longest_ms: f32,
}

impl Meter {
    fn new() -> Meter {
        Meter {
            start: std::time::Instant::now(),
            last: None,
            presents: 0,
            shown: 0,
            longest_ms: 0.0,
            over_50: 0,
            over_100: 0,
            untagged: 0,
            pauses: 0,
            sleep_ms: 0.0,
            sleep_longest_ms: 0.0,
        }
    }

    fn presented(&mut self, shown: u32) {
        let now = std::time::Instant::now();
        if let Some(last) = self.last {
            let ms = now.duration_since(last).as_secs_f32() * 1000.0;
            self.longest_ms = self.longest_ms.max(ms);
            self.over_50 += u32::from(ms > 50.0);
            self.over_100 += u32::from(ms > 100.0);
        }
        self.last = Some(now);
        self.presents += 1;
        self.shown += u64::from(shown.max(1));
        let secs = now.duration_since(self.start).as_secs_f64();
        if secs >= 5.0 {
            tracing::info!(
                "XeSS frame generation: {:.1} presents a second, {:.1} pictures shown; between presents longest {:.1} ms, {} over 50 ms, {} over 100 ms; {} without inputs, {} paused; XeLL waited {:.1} ms a present, longest {:.1}",
                f64::from(self.presents) / secs,
                self.shown as f64 / secs,
                self.longest_ms,
                self.over_50,
                self.over_100,
                self.untagged,
                self.pauses,
                self.sleep_ms / f64::from(self.presents.max(1)),
                self.sleep_longest_ms,
            );
            let last = self.last;
            *self = Meter::new();
            self.last = last;
        }
    }
}

// SAFETY: used under the presenter's lock, one thread at a time.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Intel's proxy swap chain for `hwnd` in place of a plain one, when XeSS FG is asked for; `None` (asked for or
/// not) leaves the plain one to the caller. Depth inverted, motion vectors at render size without jitter: the
/// title's (1.0.2.1); a frame of another kind is presented without generation.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if !on() { return None }
    let chain = try_swap_chain(factory, device, queue, hwnd, desc);
    if chain.is_none() { FAILED.store(true, Relaxed); }
    chain
}

fn try_swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let api = api()?;
    let mut xell = null_mut();
    // SAFETY: the host device and room for the handle.
    if unsafe { (api.xell_create)(device.as_raw(), &mut xell) } < SUCCESS || xell.is_null() {
        destroy_contexts(api, null_mut(), xell);
        tracing::warn!("XeSS frame generation: XeLL could not be made; presenting without it");
        return None;
    }
    // SAFETY: a made XeLL context. Latency reduction on (`bLowLatencyMode`, bit 0): Intel's swap chain generates
    // nothing while it is off ("Frame generation will be disabled if XeLL is not initialized and enabled",
    // xess_fg_developer_guide); each frame id is first given to `xellSleep` ([`sleep`]).
    if unsafe { (api.xell_sleep_mode)(xell, &SleepParams { minimum_interval_us: 0, bits: 1 }) } < SUCCESS {
        destroy_contexts(api, null_mut(), xell);
        return None;
    }
    let mut fg = null_mut();
    // SAFETY: as above.
    if unsafe { (api.create)(device.as_raw(), &mut fg) } < SUCCESS || fg.is_null() {
        destroy_contexts(api, fg, xell);
        tracing::warn!("XeSS frame generation: not supported on this device; presenting without it");
        return None;
    }
    let flags = INIT_INVERTED_DEPTH;
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: flags,
        // The most the card offers (a fixed number past it is refused: "invalid argument" off Intel cards, which
        // offer one); the multiplier asked is set below within it.
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode: UI_MODE_BACKBUFFER_HUDLESS,
    };
    let mut chain = null_mut();
    // SAFETY: live handles; the description, factory and queue outlive the call.
    let code = unsafe {
        (api.set_logging)(fg, LOG_WARNING, log, null_mut());
        let linked = (api.set_latency)(fg, xell);
        let code = if linked >= SUCCESS {
            (api.init_from_desc)(fg, hwnd, desc, null(), queue.as_raw(), factory.as_raw(), &params)
        } else { linked };
        if code >= SUCCESS { (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain) } else { code }
    };
    if code < SUCCESS || chain.is_null() {
        if !chain.is_null() {
            // SAFETY: any returned reference must go before destroying the context.
            drop(unsafe { IDXGISwapChain4::from_raw(chain) });
        }
        destroy_contexts(api, fg, xell);
        tracing::warn!(code, "XeSS frame generation: its swap chain could not be made; presenting without it");
        return None;
    }
    // SAFETY: the SDK hands out an IDXGISwapChain4 reference.
    let chain = match unsafe { IDXGISwapChain4::from_raw(chain) }.cast::<IDXGISwapChain3>() {
        Ok(chain) => chain,
        Err(_) => { destroy_contexts(api, fg, xell); return None }
    };
    let mut props = Properties::default();
    // SAFETY: a made context and room for the answer.
    let query = unsafe { (api.properties)(fg, &mut props) };
    let supported = props.max_supported_interpolations.min(3);
    let interpolated = interpolated_count(asked(), supported).max(1);
    // SAFETY: as above; allocate the maximum at init, then choose a live count.
    if query < SUCCESS || supported == 0 || unsafe { (api.set_interpolated)(fg, interpolated) } < SUCCESS {
        drop(chain);
        destroy_contexts(api, fg, xell);
        return None;
    }
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked_generated = asked(),
        most = supported + 1,
        multiplier = if asked() == 0 { 0 } else { interpolated + 1 },
        "XeSS frame generation: its swap chain presents"
    );
    *held() = Some(Running { fg, xell, id: 0, flags, supported, interpolated, refused_count: None, enabled: false, tagged: false, slept: None, meter: Meter::new() });
    PRESENTS.store(true, Relaxed);
    SHOWN_EACH.store(0, Relaxed);
    Some(chain)
}

/// After the caller settles the GPU and before resizing or releasing buffers.
pub(crate) fn resizing() {
    if !presents() { return }
    let mut running = held();
    if let (Some(r), Some(api)) = (running.as_mut(), api()) {
        set_enabled(api, r, false);
        r.tagged = false;
        SHOWN_EACH.store(0, Relaxed);
    }
}

/// Release contexts only after the caller has released the proxy swap chain.
pub(crate) fn destroy_proxy() {
    if !PRESENTS.swap(false, Relaxed) { return }
    SHOWN_EACH.store(0, Relaxed);
    if let (Some(r), Some(api)) = (held().take(), api()) {
        destroy_contexts(api, r.fg, r.xell);
    }
}

fn destroy_contexts(api: &Api, fg: Handle, xell: Handle) {
    // The XeLL context must outlive the FG context.
    if !fg.is_null() {
        let result = unsafe { (api.destroy)(fg) };
        if result < SUCCESS {
            tracing::warn!(result, "XeSS FG context could not be destroyed; retaining its XeLL context");
            return;
        }
    }
    if !xell.is_null() {
        unsafe { (api.xell_destroy)(xell) };
    }
}

/// F10 reports the selected native backend and the actual displayed count.
pub(crate) fn menu_status() -> Option<String> {
    if !crate::dlssfg::xess_selected() { return None }
    if asked() == 0 { return Some(larp_core::i18n::text("status.xess.off").to_owned()) }
    if let Some((version, count)) = status() {
        return Some(larp_core::i18n::format("status.xess.active", &[&version, &count]));
    }
    let key = if presents() { "status.xess.waiting" }
        else if FAILED.load(Relaxed) { "status.xess.unavailable" }
        else { "status.xess.starting" };
    Some(larp_core::i18n::text(key).to_owned())
}

fn flat(m: [[f32; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    out
}

/// Tags the frame about to be presented, on `list` (the one that copies it into the back buffer): its depth and
/// motion vectors, `hudless` (the picture before the interface planes, in `hudless_state`, `size`) and constants.
/// Without inputs (no dispatch of the layer's upscaler this frame) generation pauses.
///
/// Returns the depth and motion vector copies tagged: the caller holds them on the list until it has run. Intel's
/// swap chain records its reads of them into `list` (valid only now), and the copies' other holders (the layer's
/// slot, the title's list that wrote them) may let go of them before this list runs: a new pair is made when the
/// title's textures change size, and the title's list is reset once it has landed, while this one may still wait
/// on the card. Without this hold the card could read freed memory.
#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
) -> Option<[ID3D12Resource; 2]> {
    if !presents() { return None }
    let mut running = held();
    let r = running.as_mut()?;
    let api = api()?;
    let id = r.id;
    r.tagged = false;
    let count = interpolated_count(asked(), r.supported);
    if count == 0 {
        set_enabled(api, r, false);
        r.refused_count = None;
        // Consume any just-submitted inputs when the shared count is turned off.
        let _ = crate::dlssfg::take_for_xefg();
        return None;
    }
    if count != r.interpolated {
        // The SDK supports changing the count without reinitializing the
        // swap chain. Disable/reset history first, then apply once per edit.
        set_enabled(api, r, false);
        if r.enabled || r.refused_count == Some(count) {
            let _ = crate::dlssfg::take_for_xefg();
            return None;
        }
        let code = unsafe { (api.set_interpolated)(r.fg, count) };
        if code < SUCCESS {
            r.refused_count = Some(count);
            tracing::warn!(code, count, "XeSS FG: new multiplier refused");
            let _ = crate::dlssfg::take_for_xefg();
            return None;
        }
        r.interpolated = count;
        tracing::info!(multiplier = count + 1, "XeSS FG: multiplier changed");
    }
    r.refused_count = None;
    sleep(api, r);
    // SAFETY: a live XeLL context; markers of the frame's id.
    unsafe {
        for marker in [XELL_SIMULATION_START, XELL_SIMULATION_END, XELL_RENDERSUBMIT_START] {
            (api.xell_marker)(r.xell, id, marker);
        }
    }
    r.tagged = false;
    let Some(input) = crate::dlssfg::take_for_xefg() else {
        r.meter.untagged += 1;
        set_enabled(api, r, false);
        return None;
    };
    let want = (if input.depth_inverted { INIT_INVERTED_DEPTH } else { 0 })
        | (if input.vectors_jittered { INIT_JITTERED_MV } else { 0 })
        | (if input.vectors_at_output { INIT_HIGH_RES_MV } else { 0 });
    if want != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(made = r.flags, frame = want, "XeSS frame generation: the frame's motion vectors or depth are of another kind; presented as they are (said once)");
        }
        set_enabled(api, r, false);
        return None;
    }
    let tag = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity: RV_ONLY_NOW,
        base: [0, 0],
        size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    let Some((v, p)) = input.camera else {
        r.meter.untagged += 1;
        set_enabled(api, r, false);
        return None;
    };
    let (view, projection) = (flat(v), flat(p));
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale: input.vectors_scale,
        reset_history: u32::from(input.reset || !r.enabled),
        frame_render_time: 0.0,
    };
    let raw = list.as_raw();
    // SAFETY: a live context and an open list; the resources live until the list has run (the frame's copies are
    // kept by the next frame's dispatch only after this present).
    let code = unsafe {
        let mut code = (api.tag_resource)(r.fg, raw, id, &tag(RES_DEPTH, &input.depth, input.vectors_size, rest));
        if code >= SUCCESS {
            code = (api.tag_resource)(r.fg, raw, id, &tag(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest));
        }
        if code >= SUCCESS {
            code = (api.tag_resource)(r.fg, raw, id, &tag(RES_HUDLESS_COLOR, hudless, size, hudless_state));
        }
        if code >= SUCCESS {
            code = (api.tag_constants)(r.fg, id, &constants);
        }
        code
    };
    if code < SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(code, "XeSS frame generation: a frame could not be tagged; presented as it is (said once)");
        }
        set_enabled(api, r, false);
        // Some may have been tagged (recorded into the list) before the failure.
        return Some([input.depth, input.vectors]);
    }
    r.tagged = true;
    set_enabled(api, r, true);
    Some([input.depth, input.vectors])
}

/// XeLL's wait before the frame of `r.id`, once per id: the first XeLL call with a new id while latency reduction is on.
fn sleep(api: &Api, r: &mut Running) {
    if r.slept != Some(r.id) {
        let started = std::time::Instant::now();
        // SAFETY: a live XeLL context.
        unsafe { (api.xell_sleep)(r.xell, r.id) };
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        r.meter.sleep_ms += f64::from(ms);
        r.meter.sleep_longest_ms = r.meter.sleep_longest_ms.max(ms);
        r.slept = Some(r.id);
    }
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: a live context.
        let code = unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        if code < SUCCESS {
            tracing::warn!(code, on, "XeSS frame generation: enable/disable refused");
            SHOWN_EACH.store(0, Relaxed);
            return;
        }
        r.enabled = on;
        if !on {
            r.meter.pauses += 1;
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

/// Right before the present call: the frame's id handed to the swap chain.
pub(crate) fn before_present() {
    if !presents() { return }
    let mut running = held();
    let Some(r) = running.as_mut() else { return };
    let Some(api) = api() else { return };
    if !r.tagged || asked() == 0 { set_enabled(api, r, false); }
    // SAFETY: live contexts.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_END);
        (api.set_present_id)(r.fg, r.id);
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_START);
    }
}

/// Right after the present call: what the present showed.
pub(crate) fn after_present() {
    if !presents() { return }
    let mut running = held();
    let Some(r) = running.as_mut() else { return };
    let Some(api) = api() else { return };
    let mut status = PresentStatus::default();
    // SAFETY: live contexts and room for the answer.
    let result = unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_END);
        (api.last_status)(r.fg, &mut status)
    };
    if result < SUCCESS {
        status = PresentStatus::default();
    }
    r.id = r.id.wrapping_add(1);
    r.tagged = false;
    r.meter.presented(status.frames_presented);
    // The host counts the application's Present; the SDK reports any extra
    // pictures it presented. Feed those into both F9 panels' shared counter.
    crate::overlay::perf::presented_more(u64::from(status.frames_presented.saturating_sub(1)));
    if status.frames_presented <= 1 { SHOWN_EACH.store(0, Relaxed); }
    // Do not throttle the application with XeLL while FG is switched off.
    if asked() != 0 { sleep(api, r); }
    if r.enabled && status.frame_gen_result < 0 {
        // Said for the first few: generation is enabled again at the next tagged frame, so a lasting failure would
        // otherwise say it every other frame.
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 20 {
            tracing::warn!(result = status.frame_gen_result, "XeSS frame generation: generating failed; paused for this frame");
        }
        set_enabled(api, r, false);
        return;
    }
    if status.frames_presented > 1 {
        if GENERATED.fetch_add(u64::from(status.frames_presented - 1), Relaxed) == 0 {
            tracing::info!(shown = status.frames_presented, "XeSS frame generation: generating");
        }
        SHOWN_EACH.store(status.frames_presented, Relaxed);
    }
}
