# Withdrawn: the grad_mag_factor warning patch

This repository used to contain `0003-spiral-fitting-warn-when-the-Lasagna-manifest-s-grad.patch`. It was wrong and I have removed it. Please do not apply it or follow its advice.

The patch assumed that the fitter's `dense_grad_mag_factor` should equal the `grad_mag_factor` in a Lasagna manifest. It should not: the fitter also multiplies by `lasagna_scale`. For a field with factor 1.0 and `lasagna_scale` 4, fitted in base-volume voxels, the default 0.25 is correct, and setting 1.0 would make the winding density four times too high.

My November 2026 Progress Prize submission described this patch. That description was mistaken for the same reason. The mistake was found on 22 December 2026 by reading the code again. The CT render check in this repository is separate and is not affected by this error.

The removed file remains visible in the Git history (commit 3d8b1c82).
