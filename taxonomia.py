"""Taxonomía de tags creativos: categorías, etiquetas en español y reglas de negocio.

Las claves corresponden a los nombres de campo del taggeo Studio AI, ya normalizados
(espacios colapsados y "_ " reemplazado por "_", p. ej. "Real_ human_present" -> "Real_human_present").
"""

from __future__ import annotations

# Orden de presentación de las categorías en la app
CATEGORIAS: dict[str, list[str]] = {
    "Audio y música": [
        "Music", "Music_pace", "Exciting_music", "Powerful_music", "Number_of_speakers",
        "Total_speaking_time_proportion", "Audio_pattern_interrupt", "Laughter", "Voice_gender",
        "Audio_format", "Liquid_pouring_sfx", "Fizz_sfx", "Foam_sfx", "Bottle_opening_sfx",
        "Chilean_expressions",
    ],
    "Marca": [
        "Brand_mentioned_in_audio", "Brand_mentions_count", "Brand_mention_time_proportion",
        "Brand_name_on_screen_anytime", "Brand_present_first_2s", "Brand_present_first_5s",
        "Brand_name_100pct_time", "Brand_front_card", "Brand_end_card", "Brand_screen_time_proportion",
        "Brand_logo_hero_time_proportion", "Cobranded",
    ],
    "Producto": [
        "Product_first_appear_second", "Product_present_first_2s", "Product_present_first_5s",
        "Duration_of_product_shown", "Product_front_card", "Product_end_card", "Product_count",
        "Product_variations", "Product_combo", "Real_fruit_present", "Animated_fruit_present",
        "Product_dominant_color", "How_product_shown_at_end", "Product_hero_time_proportion",
        "Product_hero_3s_proportion", "Product_near_face",
    ],
    "Ritual de consumo": [
        "Product_demo", "Product_pouring", "Product_opening", "Foam_overflow", "Gas_bubbles_zoom",
        "Cheer_moment", "Product_consumption", "Consumption_reaction", "Transformation",
    ],
    "Mensaje y llamado a la acción": [
        "Funtional_message_on_audio", "Emotional_message_on_audio", "Functional_message_on_screen",
        "Emotional_message_on_screen", "Product_benefits", "Claim_about_product_or_brand", "Audio_rtb",
        "Text_on_screen", "Audio_CTA", "Promotion_offer", "Contest_invitation", "Person_recommendation",
        "Sustainability", "New_launch_type",
    ],
    "Personas y emociones": [
        "Real_human_present", "Real_children_present", "Real_babies_present", "Animated_human_present",
        "Animated_children_present", "Animated_babies_present", "Real_animals_present",
        "Animated_animals_present", "Celebrity_present", "Expert_shown", "Express_joy", "Express_anger",
        "Express_sadness", "Express_surprise", "Faces_closeup", "Social_experience_type", "Humor",
    ],
    "Escena y ambientación": [
        "Indoor_setting", "Outdoor_setting", "Holiday_or_event_theme", "Time_of_day", "Lighting_style",
        "Nature_setting", "Nature_time_proportion", "Nature_presence_level",
    ],
    "Formato y estilo": [
        "UGC_style", "Animated", "Close_up_shot", "Extreme_wide_shot", "Aspect_ratio", "Video_length",
        "Social_media_trend_present",
    ],
}

ETIQUETAS: dict[str, str] = {
    # Audio y música
    "Music": "Música", "Music_pace": "Ritmo de la música", "Exciting_music": "Música emocionante",
    "Powerful_music": "Música potente", "Number_of_speakers": "N.º de voces",
    "Total_speaking_time_proportion": "% del tiempo con voz", "Audio_pattern_interrupt": "Quiebre sonoro",
    "Laughter": "Risas", "Voice_gender": "Género de la voz", "Audio_format": "Formato de audio",
    "Liquid_pouring_sfx": "Sonido de líquido servido", "Fizz_sfx": "Sonido de gas",
    "Foam_sfx": "Sonido de espuma", "Bottle_opening_sfx": "Sonido de destape",
    "Chilean_expressions": "Expresiones chilenas",
    # Marca
    "Brand_mentioned_in_audio": "Marca mencionada en audio", "Brand_mentions_count": "N.º de menciones de marca",
    "Brand_mention_time_proportion": "% del tiempo con mención de marca",
    "Brand_name_on_screen_anytime": "Marca en pantalla en algún momento",
    "Brand_present_first_2s": "Marca en los primeros 2 s", "Brand_present_first_5s": "Marca en los primeros 5 s",
    "Brand_name_100pct_time": "Marca en pantalla todo el tiempo", "Brand_front_card": "Tarjeta inicial de marca",
    "Brand_end_card": "Tarjeta final de marca", "Brand_screen_time_proportion": "% del tiempo con marca en pantalla",
    "Brand_logo_hero_time_proportion": "% del tiempo con logo protagonista", "Cobranded": "Co-branding",
    # Producto
    "Product_first_appear_second": "Segundo de primera aparición del producto",
    "Product_present_first_2s": "Producto en los primeros 2 s", "Product_present_first_5s": "Producto en los primeros 5 s",
    "Duration_of_product_shown": "Segundos con producto en pantalla", "Product_front_card": "Producto en tarjeta inicial",
    "Product_end_card": "Producto en tarjeta final", "Product_count": "N.º de productos en pantalla",
    "Product_variations": "N.º de variedades", "Product_combo": "Combo de productos",
    "Real_fruit_present": "Fruta real", "Animated_fruit_present": "Fruta animada",
    "Product_dominant_color": "Color dominante del producto", "How_product_shown_at_end": "Producto al cierre",
    "Product_hero_time_proportion": "% del tiempo con producto protagonista",
    "Product_hero_3s_proportion": "Producto protagonista 3 s o más", "Product_near_face": "Producto cerca del rostro",
    # Ritual de consumo
    "Product_demo": "Demostración del producto", "Product_pouring": "Producto servido",
    "Product_opening": "Apertura del envase", "Foam_overflow": "Espuma desbordando",
    "Gas_bubbles_zoom": "Zoom a burbujas", "Cheer_moment": "Brindis", "Product_consumption": "Consumo en pantalla",
    "Consumption_reaction": "Reacción al consumo", "Transformation": "Transformación",
    # Mensaje y llamado a la acción
    "Funtional_message_on_audio": "Mensaje funcional en audio", "Emotional_message_on_audio": "Mensaje emocional en audio",
    "Functional_message_on_screen": "Mensaje funcional en pantalla",
    "Emotional_message_on_screen": "Mensaje emocional en pantalla", "Product_benefits": "Beneficios del producto",
    "Claim_about_product_or_brand": "Claim de producto o marca", "Audio_rtb": "Reason to believe en audio",
    "Text_on_screen": "Texto en pantalla", "Audio_CTA": "Llamado a la acción en audio",
    "Promotion_offer": "Promoción u oferta", "Contest_invitation": "Invitación a concurso",
    "Person_recommendation": "Recomendación de una persona", "Sustainability": "Sustentabilidad",
    "New_launch_type": "Tipo de lanzamiento",
    # Personas y emociones
    "Real_human_present": "Personas reales", "Real_children_present": "Niños reales",
    "Real_babies_present": "Bebés reales", "Animated_human_present": "Personas animadas",
    "Animated_children_present": "Niños animados", "Animated_babies_present": "Bebés animados",
    "Real_animals_present": "Animales reales", "Animated_animals_present": "Animales animados",
    "Celebrity_present": "Celebridad", "Expert_shown": "Experto", "Express_joy": "Expresión de alegría",
    "Express_anger": "Expresión de enojo", "Express_sadness": "Expresión de tristeza",
    "Express_surprise": "Expresión de sorpresa", "Faces_closeup": "Primeros planos de rostros",
    "Social_experience_type": "Tipo de experiencia social", "Humor": "Humor",
    # Escena y ambientación
    "Indoor_setting": "Interior", "Outdoor_setting": "Exterior", "Holiday_or_event_theme": "Festividad o evento",
    "Time_of_day": "Momento del día", "Lighting_style": "Iluminación", "Nature_setting": "Naturaleza",
    "Nature_time_proportion": "% del tiempo con naturaleza", "Nature_presence_level": "Presencia de naturaleza",
    # Formato y estilo
    "UGC_style": "Estética UGC", "Animated": "Animación", "Close_up_shot": "Planos cerrados",
    "Extreme_wide_shot": "Planos muy abiertos", "Aspect_ratio": "Relación de aspecto",
    "Video_length": "Duración (s)", "Social_media_trend_present": "Tendencia de redes sociales",
}

ETIQUETAS_NIVEL: dict[str, str] = {
    "ninguno": "Ninguno", "packshot": "Packshot", "firma de marca": "Firma de marca", "en uso": "En uso",
    "no aplica": "No aplica", "male": "Masculina", "female": "Femenina", "both": "Ambas", "none": "Sin voz",
    "voiceover": "Voz en off", "dialogue": "Diálogo", "mixed": "Mixto", "lento": "Lento", "medio": "Medio",
    "rapido": "Rápido", "group": "Grupal", "individual": "Individual", "sharing": "Compartida",
    "afternoon": "Tarde", "night": "Noche", "sunset": "Atardecer", "unspecified": "Sin especificar",
    "bright": "Luminosa", "dim": "Tenue", "dark": "Oscura", "high": "Alta", "medium": "Media", "low": "Baja",
    "new_flavor": "Nuevo sabor", "new_format": "Nuevo formato", "new_packaging_design": "Nuevo diseño de envase",
    "positive": "Positiva",
}

# Campos que no son tags de composición o que no se modelan
CAMPOS_CONTEXTO = ["Brand", "Category"]
CAMPOS_TEXTO_LIBRE = ["Celebrity_name", "Holiday_or_event_which"]
# Video_length se usa como control (log de la duración); Consumption_reaction replica a Product_consumption
CAMPOS_NO_MODELADOS = ["Video_length", "Consumption_reaction"]

# Tags que describen el producto o el formato de entrega, no la ejecución creativa:
# se usan para predecir, pero no se recomiendan como cambios en el plan de mejora.
NO_ACCIONABLES = {"Product_dominant_color", "New_launch_type", "Aspect_ratio", "Product_variations"}

# Implicancias lógicas al simular cambios: (tag, valor) -> cambios que deben acompañarlo
IMPLICANCIAS: dict[tuple[str, object], dict[str, object]] = {
    ("Product_present_first_2s", 1): {"Product_present_first_5s": 1, "Product_first_appear_second": ("max", 1)},
    ("Brand_present_first_2s", 1): {"Brand_present_first_5s": 1, "Brand_name_on_screen_anytime": 1},
    ("Brand_present_first_5s", 0): {"Brand_present_first_2s": 0},
    ("Product_present_first_5s", 0): {"Product_present_first_2s": 0},
}

# Tags medidos en segundos (no pueden superar la duración del aviso) o en porcentaje (0 a 100)
TAGS_SEGUNDOS = {"Duration_of_product_shown", "Product_first_appear_second"}
TAGS_PORCENTAJE = {c for cat in CATEGORIAS.values() for c in cat if c.endswith("_proportion")} - {
    "Product_hero_3s_proportion"}


def categoria_de(tag: str) -> str:
    """Categoría de un tag (acepta tags expandidos del tipo 'Voice_gender=male')."""
    base = tag.split("=")[0]
    for cat, tags in CATEGORIAS.items():
        if base in tags:
            return cat
    return "Otros"


def etiqueta(tag: str) -> str:
    """Etiqueta legible en español; para niveles categóricos usa 'Campo: nivel'."""
    if "=" in tag:
        base, nivel = tag.split("=", 1)
        return f"{ETIQUETAS.get(base, base)}: {ETIQUETAS_NIVEL.get(nivel, nivel.capitalize())}"
    return ETIQUETAS.get(tag, tag)


def etiqueta_nivel(nivel: object) -> str:
    return ETIQUETAS_NIVEL.get(str(nivel), str(nivel).capitalize())
