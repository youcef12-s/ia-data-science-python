"""
Génération d'images par IA — Replicate API
Modèles supportés : Stable Diffusion XL, Flux
"""

import os
import sys
import urllib.request
from pathlib import Path

try:
    import replicate
except ImportError:
    print("Installe d'abord : pip install replicate")
    sys.exit(1)


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

MODELES = {
    "sdxl": "stability-ai/sdxl:39ed52f2a78e934b3ba6e2a89f5b1c712de7dfea535525255b1aa35c5565e08b",
    "flux":  "black-forest-labs/flux-schnell",
}

DOSSIER_SORTIE = Path("images_generees")
DOSSIER_SORTIE.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# Fonctions
# ─────────────────────────────────────────────

def generer_image(prompt: str, modele: str = "sdxl", nom_fichier: str = None) -> str:
    """
    Génère une image à partir d'un prompt texte via l'API Replicate.

    Args:
        prompt      : description textuelle de l'image
        modele      : clé dans MODELES ("sdxl" ou "flux")
        nom_fichier : nom du fichier de sortie (sans extension)

    Returns:
        Chemin vers l'image sauvegardée
    """
    if modele not in MODELES:
        raise ValueError(f"Modèle inconnu : {modele}. Choix : {list(MODELES.keys())}")

    api_token = os.environ.get("REPLICATE_API_TOKEN")
    if not api_token:
        raise EnvironmentError(
            "Variable REPLICATE_API_TOKEN manquante.\n"
            "Exporte-la : export REPLICATE_API_TOKEN=ton_token"
        )

    print(f"[->] Génération avec {modele.upper()} : « {prompt} »")
    output = replicate.run(MODELES[modele], input={"prompt": prompt})

    # L'API retourne une liste d'URLs ou un FileOutput selon la version
    url = output[0] if isinstance(output, list) else str(output)

    nom = nom_fichier or prompt[:40].replace(" ", "_").replace("/", "-")
    chemin = DOSSIER_SORTIE / f"{nom}.png"
    urllib.request.urlretrieve(url, chemin)

    print(f"[OK] Image sauvegardée : {chemin}")
    return str(chemin)


def generer_serie(prompts: list, modele: str = "sdxl") -> list:
    """Génère plusieurs images d'un coup."""
    return [generer_image(p, modele=modele) for p in prompts]


# ─────────────────────────────────────────────
# Exemples
# ─────────────────────────────────────────────

if __name__ == "__main__":

    exemples = [
        "a futuristic city at night, cyberpunk style, neon lights, digital art",
        "a neural network visualized as a glowing web of neurons, dark background",
        "a robot reading a book in a library, oil painting",
    ]

    print("=== Générateur d'images IA ===\n")

    # Générer une seule image
    generer_image(exemples[0], modele="sdxl")

    # Générer une série
    # generer_serie(exemples, modele="sdxl")
