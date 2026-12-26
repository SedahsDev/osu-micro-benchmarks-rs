//! A posted non-blocking OpenSHMEM collective.
//!
//! Thin wrapper over [`openshmem::coll::CollectiveRequest`] so the
//! benchmark binaries never name openshmem types directly; the request
//! drives the transport on every poll (openshmem's progress guarantee), so
//! a plain `wait` can never starve the collective.

/// A posted non-blocking collective.
///
/// Poll with [`Self::test`] or drive to completion with [`Self::wait`]. The
/// result is then in the destination, which this borrows until it is dropped.
pub struct OsURequest<'a> {
    inner: openshmem::coll::CollectiveRequest<'a>,
}

impl<'a> OsURequest<'a> {
    pub(crate) fn new(inner: openshmem::coll::CollectiveRequest<'a>) -> Self {
        Self { inner }
    }

    /// Poll once. Returns `true` when the collective has completed.
    pub fn test(&mut self) -> bool {
        self.inner
            .test()
            .unwrap_or_else(|error| panic!("non-blocking collective test failed: {error}"))
    }

    /// Drive progress until the collective completes.
    pub fn wait(&mut self) {
        self.inner
            .wait()
            .unwrap_or_else(|error| panic!("non-blocking collective wait failed: {error}"));
    }
}
