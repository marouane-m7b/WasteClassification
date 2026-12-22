from io import BytesIO

from PIL import Image, UnidentifiedImageError
from torchvision.models import MobileNet_V2_Weights


PREPROCESSING = "MobileNet_V2_Weights.IMAGENET1K_V2"
IMAGE_SIZE = 224
MAX_PIXELS = 16_000_000
FORMATS = ("JPEG", "PNG", "WEBP")
transform = MobileNet_V2_Weights.IMAGENET1K_V2.transforms()


def prepare_image(content):
    try:
        with Image.open(BytesIO(content), formats=FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("L'image dépasse 16 mégapixels.")
            return transform(image.convert("RGB")).unsqueeze(0)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as error:
        raise ValueError("Fichier image invalide. Formats acceptés : JPEG, PNG et WebP.") from error
