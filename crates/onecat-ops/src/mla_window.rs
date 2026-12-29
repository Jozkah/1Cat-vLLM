// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Long passes of a latent attention over the last tokens, which a rank takes without the others.

use anyhow::Result;
use onecat_sys::ffi::{OnecatMlaLatent576EarlierDesc, OnecatMlaLatent576WindowDesc, OnecatStream};
use onecat_sys::{check, ffi};

/// A long pass over the last tokens, by a rank alone.
pub fn attn_mla_latent576_window(
    desc: &OnecatMlaLatent576WindowDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_latent576_window(desc, stream) })?;
    Ok(())
}

/// What this rank has of the rows that such a pass reads from before it, and zeros for the others' rows.
pub fn attn_mla_latent576_earlier_rows(
    desc: &OnecatMlaLatent576EarlierDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_latent576_earlier_rows(desc, stream) })?;
    Ok(())
}
