# Models

The weights are not distributed; download them from their original sources (see "Models" in the main
[README](../README.md) for links, licences and checksums) and place them as follows:

```
models/
  arc2face/arcface.onnx                                          Arc2Face identity encoder (Hugging Face FoivosPar/Arc2Face)
  buffalo_l/det_10g.onnx                                         SCRFD-10G detector (InsightFace buffalo_l pack)
  curricularface/CurricularFace_Backbone.pth                     CurricularFace IR-101 (CurricularFace repository)
  glint360k/IR_101_glint360k_webface_glinms1m_megaface.onnx      TFace IR-101 (Tencent TFace model zoo)
  glintr100/glintr100.onnx                                       InsightFace R100 (InsightFace antelopev2 pack)
  uniface/UniFace_LResNet50EIR_casiawebface.onnx                 UniFace R50 (UniFace repository, model.onnx renamed)
```

The folder `buffalo_l` must keep its name, because InsightFace looks the detector up by pack name.
