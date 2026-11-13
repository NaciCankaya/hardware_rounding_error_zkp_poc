//! Typed views of a trace row: a `#[repr(C)]` struct whose fields are all `T` (or
//! arrays / structs of `T`) laid over a slice of `T`, as in the Plonky3 examples.

/// Views `row` as `C`. Panics if the length does not match `size_of::<C<u8>>()`.
pub fn view<T, C>(row: &[T]) -> &C {
    let (pre, rows, suf) = unsafe { row.align_to::<C>() };
    assert!(pre.is_empty() && suf.is_empty() && rows.len() == 1, "row width mismatch");
    &rows[0]
}

pub fn view_mut<T, C>(row: &mut [T]) -> &mut C {
    let (pre, rows, suf) = unsafe { row.align_to_mut::<C>() };
    assert!(pre.is_empty() && suf.is_empty() && rows.len() == 1, "row width mismatch");
    &mut rows[0]
}
