# Data

The images are not distributed; obtain the datasets from their providers under their terms (see "Data" in the
main [README](../README.md)). Each folder holds one dataset version, laid out as `<dataset>/<identity>/<image>`:

| Folder | Content |
|---|---|
| `FEI`, `HPID`, `MUCT`, `CFPW`, `NCKU` | Real images, as distributed by the providers |
| `FEI_`, `HPID_`, `MUCT_`, `CFPW_`, `NCKU_` | 13 Arc2Face images per identity, `generated_1.png` … `generated_13.png` |
| `FEI26`, `HPID26`, `MUCT26`, `CFPW26`, `NCKU26` | The real and the generated images together, in the same identity folders |

The generated images are made with the [Arc2Face](https://github.com/foivospar/Arc2Face) code, as described in
"Generating the Arc2Face images" in the main README. A pair of images is genuine when both are in the same
identity folder.
