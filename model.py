from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

def load_model():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor

def predict_image(image: Image.Image, model, processor):
    # Scene categories to classify
    texts = [
  "white t-shirt", "black leather jacket", "blue jeans", "red dress", "plaid shirt", "leather boots",
  "denim jacket", "white sneakers", "black pants", "formal suit", "striped shirt", "floral dress",
  "wool coat", "running shoes", "cardigan sweater", "leather belt", "sun hat", "denim shorts",
  "linen pants", "cotton blouse", "silk scarf", "polo shirt", "sports jacket", "cargo pants",
  "denim skirt", "raincoat", "tank top", "loafers", "down jacket", "baseball cap", "turtleneck sweater",
  "track pants", "blazer jacket", "swimwear", "tracksuit", "denim vest", "sweatshirt", "peacoat",
  "overcoat", "parka jacket", "cargo shorts", "lace dress", "khaki pants", "oxford shirt", "pump shoes",
  "sundress", "puffer jacket", "wide leg pants", "cropped top", "maxi dress", "chinos", "cardigan",
  "leather gloves", "track jacket", "crewneck t-shirt", "peasant blouse", "double breasted coat",
  "bomber jacket", "running tights", "beret hat", "denim overalls", "sun dress", "legging pants",
  "bow tie", "peep-toe heels", "wrap dress", "culottes", "ankle boots", "shearling coat", "fleece jacket",
  "mesh top", "halter dress", "platform shoes", "zip-up hoodie", "tweed jacket", "denim shirt",
  "mini skirt", "espadrille shoes", "fitted blazer", "flannel shirt", "fishnet stockings",
  "halter top", "ballet flats", "pleated skirt", "chambray shirt", "quilted jacket", "slip dress",
  "thermal shirt", "oxford shoes", "trench coat", "little black dress", "boat shoes", "denim jacket with patches",
  "crop sweatshirt", "parka coat", "belted trench coat", "argyle sweater", "polo dress",
  "cami top", "faux fur coat", "fingerless gloves", "riding boots", "cropped cardigan",
  "denim romper", "sweater dress", "athletic shorts", "jersey dress", "fishtail skirt",
  "leather skirt", "legging tights", "poncho", "wrap skirt", "bell sleeve blouse",
  "distressed jeans", "peplum top", "wide brim hat", "baseball hoodie", "slip-on sneakers",
  "denim jacket with patches", "long sleeve shirt", "striped dress", "fitted turtleneck",
  "anorak jacket", "pearl necklace", "satin blouse", "lace top", "boiler suit", "Co-ord set",
  "wrap cardigan", "silk blouse", "choker necklace", "denim jumpsuit", "overalls", "pinafore dress",
  "sequin dress", "velvet blazer", "cape coat", "cropped jacket", "puffer vest", "thermal leggings",
  "baseball tee", "denim pencil skirt", "high waisted jeans", "jersey top", "ruffled blouse",
  "wide leg jumpsuit", "slip skirt", "blouson jacket", "corduroy pants", "halter jumpsuit",
  "fishnet tights", "lace skirt", "puffer coat", "faux leather pants", "double breasted blazer",
  "oversized sweater", "lace camisole", "fitted jeans", "chambray dress", "tailored blazer",
  "peasant dress", "chunky sweater", "cut-out dress", "velvet dress", "off shoulder top",
  "denim shirt dress", "polo neck dress", "denim boyfriend jeans", "slouchy cardigan",
  "pastel dress", "floral skirt", "scarf", "baseball jacket", "puffer sweater", "knit dress",
  "wrap blouse", "sequinned top", "ombre dress", "fitted shirt", "high neck sweater",
  "denim bermuda shorts", "cropped sweater", "quilted vest", "embroidered dress", "pleated trousers",
  "denim pinafore", "jersey skirt", "wrap jumpsuit", "cropped blazer", "pinafore skirt",
  "wide leg trousers", "ruffle dress", "denim shift dress", "linen dress", "padded jacket",
  "biker jacket", "fitted blouse", "longline blazer", "denim dungarees", "peasant blouse",
  "crochet top", "off the shoulder dress", "tunic dress", "anorak coat", "tie dye t-shirt",
  "cargo jacket", "satchel bag", "button down shirt", "leather jacket with studs", "belted waistcoat",
  "handbag", "bucket hat", "cashmere sweater", "cashmere coat", "silk dress", "flared jeans",
  "leather backpack", "denim mini dress", "velvet pants", "wool trousers", "vest top",
  "athleisure wear", "culotte jumpsuit", "denim jacket with fur", "crochet dress",
  "v-neck sweater", "pencil skirt", "knee high boots", "pearl earrings", "denim cap",
  "denim jumpsuit", "fringe jacket", "lace gloves", "harem pants", "striped blazer",
  "plush coat", "trouser suit", "boxy jacket", "denim shirt with embroidery", "cropped coat",
  "patterned scarf", "faux leather jacket", "lace kimono", "cotton dress", "denim trucker jacket",
  "sheer blouse", "sequin skirt", "legging shorts", "faux fur vest", "fitted trench coat",
  "fisherman sweater", "jogging bottoms", "silk scarf", "pleated mini skirt", "boho dress",
]


    # Prepare inputs
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

    # Forward pass
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image

    # Calculate probabilities
    probs = logits_per_image.softmax(dim=1)

    # Get top prediction
    top_prob, top_idx = torch.topk(probs, 1)
    predicted_label = texts[top_idx[0].item()]
    confidence = round(top_prob[0].item(), 3)

    return {"label": predicted_label, "confidence": confidence}
