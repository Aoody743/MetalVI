//! Which compute programs get the host's group base (`Lower::one_dimensional`).

use super::*;

impl Lower<'_> {
    /// Whether the program is a compute program that reads its group's
    /// number in x, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included): x then
    /// counts from the host's first group, so a dispatch can come in parts
    /// along x.
    ///
    /// Programs that also read y or z get it too (since 2026-11-29): the
    /// host cuts only one-row records (y = z = 1) along x, where y and z
    /// are 0 in every part, and gives other records whole to the first part
    /// (base 0). Before, `CS_RayMiss` / `CS_ScreenProbe_RayMiss` and six
    /// more (they read gid.y) had no base, could not be cut, and ran 32 of
    /// their 940 / 3,705 groups: the sky's share of GI and reflections was
    /// written for 1-3% of the rays (CHAR-HANDOFF).
    pub(super) fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self.x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        let x_only = !reads(1) && !reads(2);
        matches!(self.x.native.io, StageIo::Cs(_))
            && reads(0)
            && (x_only || super::super::group_base_2d())
            && words <= MOST
            && !crate::spill::is_spilled(self.x.native)
    }
}
