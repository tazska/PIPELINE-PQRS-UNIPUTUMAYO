# -*- coding: utf-8 -*-
"""
preprocessing.py — MÓDULO 1 DEL PIPELINE
=========================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

Implementa las dos rutas de preprocesamiento definidas en el Objetivo 2:

  RUTA CLÁSICA (RNN / LSTM / GRU)
    minúsculas, sin tildes, sin caracteres especiales, sin stopwords,
    tokenización por palabras, vocabulario construido desde train.

  RUTA TRANSFORMER (DistilBERT / DistilBETO / ALBETO)
    limpieza mínima: se conserva puntuación y stopwords, porque el modelo
    fue preentrenado con ellas. La tokenización la hace el tokenizer del
    propio modelo, no este archivo.

Aplicar la ruta clásica a un transformer (o viceversa) invalida la comparación.
"""
import re
import unicodedata
from collections import Counter

import config

# Stopwords en español. Lista fija y explícita para que el experimento sea
# reproducible sin depender de la versión de NLTK/spaCy instalada.
STOPWORDS_ES = set("""
de la que el en y a los del se las por un para con no una su al lo como mas pero
sus le ya o este si porque esta entre cuando muy sin sobre tambien me hasta hay
donde quien desde todo nos durante todos uno les ni contra otros ese eso ante
ellos e esto mi antes algunos que unos yo otro otras otra el tanto esa estos
mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros mis
tu te ti tus ellas nosotras vosotros vosotras os nuestro nuestra nuestros
nuestras vuestro vuestra vuestros vuestras esos esas estoy esta estamos estais
estan este estes estemos esteis esten estare estaras estara estaremos estareis
estaran ha han he has hemos habeis soy eres es somos sois son fui fue fuimos
fueron ser
""".split())

TOKEN_PAD = "<PAD>"
TOKEN_UNK = "<UNK>"


# =============================================================================
# Construcción del texto de entrada (común a ambas rutas)
# =============================================================================
def construir_texto_entrada(titulo, descripcion):
    """
    Une título y descripción según el contrato del Objetivo 2.

    El título puede venir vacío (~13% del corpus: PQRS sin asunto, hallazgo
    confirmado en las entrevistas). En ese caso se usa solo la descripción,
    sin dejar separadores sueltos que introduzcan ruido.
    """
    titulo = "" if titulo is None else str(titulo).strip()
    descripcion = "" if descripcion is None else str(descripcion).strip()

    if titulo.lower() in ("", "nan"):
        return descripcion
    if descripcion.lower() in ("", "nan"):
        return titulo
    return f"{titulo}{config.SEPARADOR_CAMPOS}{descripcion}"


# =============================================================================
# RUTA CLÁSICA
# =============================================================================
def quitar_tildes(texto):
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def limpiar_clasico(texto):
    """Limpieza agresiva para modelos recurrentes sin preentrenamiento."""
    texto = texto.lower()
    texto = quitar_tildes(texto)
    texto = re.sub(r"[^a-zñ\s]", " ", texto)      # solo letras y espacios
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def tokenizar_clasico(texto, quitar_stopwords=True):
    """Devuelve la lista de tokens de un texto ya limpio."""
    tokens = limpiar_clasico(texto).split()
    if quitar_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS_ES]
    return [t for t in tokens if len(t) > 2]


class VocabularioClasico:
    """
    Vocabulario para la ruta clásica.

    Se construye EXCLUSIVAMENTE desde el conjunto de entrenamiento. Construirlo
    con val o test sería fuga de información (data leakage): el modelo conocería
    palabras que solo aparecen en los datos de evaluación.
    """

    def __init__(self, min_frecuencia=None):
        self.min_frecuencia = (min_frecuencia
                               if min_frecuencia is not None
                               else config.CLASICO["min_frecuencia_vocab"])
        self.palabra_a_id = {}
        self.id_a_palabra = {}
        self.ajustado = False

    def ajustar(self, textos_train):
        contador = Counter()
        for texto in textos_train:
            contador.update(tokenizar_clasico(texto))

        self.palabra_a_id = {TOKEN_PAD: 0, TOKEN_UNK: 1}
        for palabra, frec in contador.most_common():
            if frec >= self.min_frecuencia:
                self.palabra_a_id[palabra] = len(self.palabra_a_id)

        self.id_a_palabra = {i: p for p, i in self.palabra_a_id.items()}
        self.ajustado = True
        print(f"[Vocabulario] {len(self.palabra_a_id)} tokens "
              f"(incluye {TOKEN_PAD} y {TOKEN_UNK}), "
              f"construido solo desde train.")
        return self

    @property
    def tamano(self):
        assert self.ajustado, "El vocabulario no ha sido ajustado."
        return len(self.palabra_a_id)

    def texto_a_ids(self, texto, max_longitud=None):
        """Convierte un texto a una secuencia de ids con padding/truncado."""
        assert self.ajustado, "El vocabulario no ha sido ajustado."
        max_longitud = max_longitud or config.MAX_LONGITUD

        tokens = tokenizar_clasico(texto)
        ids = [self.palabra_a_id.get(t, self.palabra_a_id[TOKEN_UNK])
               for t in tokens]

        ids = ids[:max_longitud]
        longitud_real = max(len(ids), 1)          # nunca 0: romperia pack_padded
        ids += [self.palabra_a_id[TOKEN_PAD]] * (max_longitud - len(ids))
        return ids, longitud_real

    def guardar(self, ruta_json):
        import json
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(self.palabra_a_id, f, ensure_ascii=False, indent=2)

    def cargar(self, ruta_json):
        import json
        with open(ruta_json, encoding="utf-8") as f:
            self.palabra_a_id = json.load(f)
        self.id_a_palabra = {i: p for p, i in self.palabra_a_id.items()}
        self.ajustado = True
        return self


# =============================================================================
# RUTA TRANSFORMER
# =============================================================================
def limpiar_transformer(texto):
    """
    Limpieza mínima: solo normaliza espacios en blanco.

    NO se quitan tildes, puntuación ni stopwords: DistilBERT, DistilBETO y
    ALBETO fueron preentrenados con texto natural completo, y removerlas
    degrada su desempeño. La tokenización subword la hace el tokenizer del
    modelo, no este archivo.
    """
    texto = str(texto).replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", texto).strip()


# =============================================================================
# Prueba rápida
# =============================================================================
if __name__ == "__main__":
    ejemplo_titulo = "Solicitud de cancelación definitiva de matrícula"
    ejemplo_desc = ("Por medio de la presente, yo, Sara Rosero, estudiante del "
                    "programa de Ingeniería Civil, solicito la cancelación.")
    texto = construir_texto_entrada(ejemplo_titulo, ejemplo_desc)
    print("ENTRADA:", texto[:90], "...\n")
    print("CLÁSICO :", tokenizar_clasico(texto)[:12])
    print("TRANSFOR:", limpiar_transformer(texto)[:90], "...")
    print()
    sin_titulo = construir_texto_entrada("", ejemplo_desc)
    print("Sin título ->", sin_titulo[:60], "...")
