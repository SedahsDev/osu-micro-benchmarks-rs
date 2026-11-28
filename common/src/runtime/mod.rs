//! OpenSHMEM runtime initialization and the OSU communication veneer.
//!
//! `osu-common` wraps the openshmem-rs library: PMIx bootstrap, the UCX
//! transport, the symmetric heap, and the UCC collectives all live behind
//! `openshmem::init`. Binaries REQUIRE a PMIx launcher (e.g.
//! `prterun -np 2 <bin>`) — there is no standalone fallback; the context
//! fails loudly when `PMIX_RANK` is unset (the gups-rs pattern).
//!
//! ## Usage
//!
//! ```rust,ignore
//! let ctx = OsUContext::init();
//! let partner = 1 - ctx.rank();
//! ctx.barrier();
//! // ... openshmem rma / coll operations ...
//! drop(ctx); // finalizes OpenSHMEM
//! ```

mod context;
mod request;
mod sym;

pub use context::{OsUContext, sum_blocks};
pub use request::OsURequest;
pub use sym::{SymWindow, reserve_symmetric_heap};
