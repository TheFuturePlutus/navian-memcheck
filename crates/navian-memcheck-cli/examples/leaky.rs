//! A deliberately leaky target for exercising the soak CLI: grows RSS ~2 MB every
//! 100 ms and never frees. Used only to prove the CLI's plateau check fires.
//! Fills with a non-zero byte so the pages are actually committed (resident).
fn main() {
    let mut kept: Vec<Vec<u8>> = Vec::new();
    let mut n: u8 = 1;
    loop {
        kept.push(vec![n; 2 * 1024 * 1024]); // 2 MB, non-zero → resident, retained
        n = n.wrapping_add(1).max(1);
        std::hint::black_box(kept.last());
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}
