// often the third file, after library and error handling are set
use reason_lm::config::Config;
use reason_lm::weights::Model;
use reason_lm::model::State;
use safetensors::SafeTensors;
use std::{path::Path};
use reason_lm::error::Result;
// use rand::RngExt;

use tokenizers::Tokenizer;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

// counts every heap allocation in the process, to prove forward() allocates nothing
struct CountingAllocator;
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn main() -> Result<()> {
    let model_dir: &str = "../models/qwen2.5-0.5b-instruct";
    let cfg = Config::load(Path::new(&format!("{model_dir}/config.json")))?;
    println!("{} {} {}", cfg.head_dim(), cfg.num_key_value_heads, cfg.group_size());
    
    let st_bytes = std::fs::read(format!("{model_dir}/model.safetensors"))?;
    // getting metadata to look up tensors from a shared byte buffer.
    let st = SafeTensors::deserialize(&st_bytes)?;
    
    // let mut rng = rand::rng();
    // for (name, t) in st.tensors() {
    //     if rng.random::<f32>() < 0.1 {
    //         println!("{name} {:?} {:?}", t.dtype(), t.shape());
    //     }
    // }

    println!("total # tensors: {}", st.len());

    // load our model into memory!
    let qwen2: Model = Model::load(Path::new(model_dir))?;
    qwen2.print_param_stats();

 
    Ok(())
}