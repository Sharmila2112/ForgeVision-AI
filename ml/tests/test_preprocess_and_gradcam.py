import numpy as np
import pytest
import torch
from PIL import Image

from forgevision_ml.data.preprocess import preprocess, to_tensor_array
from forgevision_ml.explain.gradcam import grad_cam
from forgevision_ml.models.architectures import ConvAutoencoder, SmallCNN


def test_tensor_array_is_chw_and_scaled() -> None:
    image = Image.new("L", (10, 6), color=255)

    array = to_tensor_array(image, size=16)

    assert array.shape == (1, 16, 16)
    assert array.dtype == np.float32
    assert float(array.max()) == pytest.approx(1.0)


def test_preprocess_produces_requested_channels() -> None:
    rgb = Image.new("RGB", (8, 8), color=(10, 20, 30))

    assert preprocess(rgb, size=12, channels=3).shape == (3, 12, 12)
    assert preprocess(rgb, size=12, channels=1).shape == (1, 12, 12)


def test_small_cnn_output_shape() -> None:
    model = SmallCNN(num_classes=4, in_channels=1).eval()

    assert model(torch.rand(2, 1, 32, 32)).shape == (2, 4)


def test_autoencoder_preserves_image_shape() -> None:
    model = ConvAutoencoder(in_channels=1).eval()

    out = model(torch.rand(2, 1, 32, 32))

    assert out.shape == (2, 1, 32, 32)
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0


def test_grad_cam_returns_normalised_heatmap_at_input_size() -> None:
    torch.manual_seed(0)
    model = SmallCNN(num_classes=3, in_channels=1)

    heat, index = grad_cam(model, torch.rand(1, 1, 32, 32), model.target_layer)

    assert heat.shape == (32, 32)
    assert 0.0 <= float(heat.min()) and float(heat.max()) <= 1.0
    assert 0 <= index < 3


def test_grad_cam_uses_requested_class() -> None:
    torch.manual_seed(0)
    model = SmallCNN(num_classes=3, in_channels=1)

    _, index = grad_cam(model, torch.rand(1, 1, 32, 32), model.target_layer, class_index=2)

    assert index == 2


def test_grad_cam_rejects_batches() -> None:
    model = SmallCNN(num_classes=2, in_channels=1)

    with pytest.raises(ValueError, match="single image"):
        grad_cam(model, torch.rand(2, 1, 32, 32), model.target_layer)


# --- Grad-CAM per architecture (regression: ResNet-18 had no `target_layer`, so explain() raised) -----------------


def test_find_target_layer_per_architecture():
    import pytest

    from forgevision_ml.explain.gradcam import ExplanationUnavailable, find_target_layer
    from forgevision_ml.models.architectures import SmallCNN, build_resnet18, build_vit_small

    cnn = SmallCNN(num_classes=2, in_channels=1)
    assert find_target_layer(cnn) is cnn.target_layer
    resnet = build_resnet18(num_classes=2, pretrained=False)
    assert find_target_layer(resnet) is resnet.layer4
    with pytest.raises(ExplanationUnavailable):
        find_target_layer(build_vit_small(num_classes=2, image_size=32))


def test_resnet18_predictor_explains_and_vit_predictor_refuses(tmp_path):
    import pytest
    from PIL import Image

    from forgevision_ml.data.synthetic import generate_classification_smoke
    from forgevision_ml.explain.gradcam import ExplanationUnavailable
    from forgevision_ml.inference.predictors import open_predictor
    from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier

    manifest = generate_classification_smoke(tmp_path / "data", seed=0, per_class_train=4, per_class_test=2)
    image = Image.new("RGB", (40, 40), (90, 90, 90))
    for arch in ("resnet18", "vit_small"):
        train_classifier(ClassifierTrainConfig(manifest_path=manifest, output_dir=tmp_path / arch, model_name=f"t-{arch}",
                                               architecture=arch, image_size=32, epochs=1, batch_size=4))
        predictor = open_predictor(tmp_path / arch)
        if arch == "resnet18":
            heat, index = predictor.explain(image)
            assert heat.shape == (32, 32) and 0.0 <= heat.min() and heat.max() <= 1.0
            assert 0 <= index < len(predictor.class_names)
        else:
            with pytest.raises(ExplanationUnavailable):
                predictor.explain(image)
            assert predictor.predict(image)["predicted_class"] in predictor.class_names
