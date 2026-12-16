import logging

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def basic_detection_train_lol_model(
    data_yaml,
    project_name,
    model_name="v1_base_model",
    weights="yolo11s.pt",
    device=0,
    plots=True,
    epochs=100,
    imgsz=640,
    batch=16,
    lr0=0.01,
):
    cuda_ok = torch.cuda.is_available()
    logger.info("CUDA available: %s", cuda_ok)
    if cuda_ok:
        logger.info("Device: %s", torch.cuda.get_device_name(0))
    else:
        logger.warning("CUDA is unavailable; training will run on CPU and may be very slow.")

    logger.info("Wagi startowe: %s", weights)
    logger.info("Hiperparametry: epochs=%d imgsz=%d batch=%d lr0=%s", epochs, imgsz, batch, lr0)
    logger.info("Output: project=%s name=%s", project_name, model_name)

    model = YOLO(weights)

    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        mosaic=1.0,
        mixup=0.2,
        hsv_v=0.6,
        perspective=0.0005,
        lr0=lr0,
        device=device,
        project=project_name,
        name=model_name,
        plots=plots
    )

    logger.info("Training complete.")
