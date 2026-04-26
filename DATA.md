# Data Requirements

This repository does not include the Egg reservoir datasets.

## Required directories

The experiment configs expect these directories to exist at the repository root:

- `Egg_Model_Data_Files_v2`
- `Egg_Model_Data_Files_v2_coarse_30x30x7`

In the original workspace, these lived at:

- `/mnt/SHARE/cBO/Egg_Model_Data_Files_v2`
- `/mnt/SHARE/cBO/Egg_Model_Data_Files_v2_coarse_30x30x7`

## Expected layout

At minimum, the code expects:

- `Egg_Model_Data_Files_v2/Eclipse/`
- `Egg_Model_Data_Files_v2/Permeability_Realizations/`
- `Egg_Model_Data_Files_v2_coarse_30x30x7/Eclipse/`
- `Egg_Model_Data_Files_v2_coarse_30x30x7/Permeability_Realizations/`

The configs in `cbo_flow/` refer to these directories through relative `dataset_root` paths.

## Size

Approximate sizes in the original workspace:

- `Egg_Model_Data_Files_v2`: `166M`
- `Egg_Model_Data_Files_v2_coarse_30x30x7`: `21M`

## Notes

- The large `runs/` cache is not required to start from scratch.
- If these directories are missing, experiment scripts will fail when they try to build simulator work directories.
