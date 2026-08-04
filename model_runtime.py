from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


CLASSIFICATION_FEATURES = [
    "mes_num",
    "dia_semana_num",
    "hora_decimal",
    "es_fin_semana",
    "tipo_pedido",
    "cantidad_items",
    "zona_entrega",
    "carga_trabajo",
]

REGRESSION_FEATURES = [
    "mes_num",
    "dia_semana_num",
    "es_fin_semana",
    "pizzas_dia_anterior",
    "pizzas_hace_7_dias",
    "promedio_7_dias",
]


class ModelRuntime:
    def __init__(self) -> None:
        self.models_dir = Path(
            os.getenv(
                "ML_MODELS_DIR",
                Path(__file__).resolve().parent / "modelos",
            )
        ).resolve()

        self.version = "1.0.0"
        self.classification_model: Any = None
        self.regression_model: Any = None
        self.classification_metadata: dict[str, Any] = {}
        self.regression_metadata: dict[str, Any] = {}
        self.rules_artifact: dict[str, Any] = {}
        self.catalog: list[str] = []
        self.loaded = False

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for block in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(block)

        return digest.hexdigest()

    @staticmethod
    def _read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _required_path(self, name: str) -> Path:
        path = self.models_dir / name

        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el artefacto requerido: {path}"
            )

        return path

    def _verify_manifest(self) -> None:
        manifest_path = self.models_dir / "manifest_modelos.json"

        if not manifest_path.exists():
            return

        manifest = self._read_json(manifest_path)
        self.version = str(
            manifest.get("version", self.version)
        )

        artifacts = manifest.get("artifacts", {})

        for name, info in artifacts.items():
            path = self.models_dir / name
            expected_hash = info.get("sha256")

            if not path.exists() or not expected_hash:
                continue

            actual_hash = self._sha256(path)

            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"El hash de {name} no coincide con "
                    "manifest_modelos.json."
                )

    def load_all(self) -> None:
        self._verify_manifest()

        classification_path = self._required_path(
            "clasificacion_entrega_pipeline.joblib"
        )
        classification_metadata_path = self._required_path(
            "clasificacion_entrega_metadata.json"
        )
        regression_path = self._required_path(
            "regresion_pizzas_pipeline.joblib"
        )
        regression_metadata_path = self._required_path(
            "regresion_pizzas_metadata.json"
        )
        rules_path = self._required_path(
            "reglas_recomendacion.json"
        )
        catalog_path = self._required_path(
            "productos_recomendacion.json"
        )

        self.classification_model = joblib.load(
            classification_path
        )
        self.regression_model = joblib.load(
            regression_path
        )
        self.classification_metadata = self._read_json(
            classification_metadata_path
        )
        self.regression_metadata = self._read_json(
            regression_metadata_path
        )
        self.rules_artifact = self._read_json(
            rules_path
        )
        self.catalog = self._read_json(catalog_path)

        actual_classification_features = (
            self.classification_metadata.get(
                "variables_entrada"
            )
        )
        actual_regression_features = (
            self.regression_metadata.get(
                "variables_entrada"
            )
        )

        if actual_classification_features != CLASSIFICATION_FEATURES:
            raise RuntimeError(
                "El orden de variables de clasificación "
                "no coincide con el contrato."
            )

        if actual_regression_features != REGRESSION_FEATURES:
            raise RuntimeError(
                "El orden de variables de regresión "
                "no coincide con el contrato."
            )

        rules = self.rules_artifact.get("reglas")

        if not isinstance(rules, list) or not rules:
            raise RuntimeError(
                "El artefacto de recomendación no contiene reglas."
            )

        if not isinstance(self.catalog, list) or not self.catalog:
            raise RuntimeError(
                "El catálogo de recomendación está vacío."
            )

        self.loaded = True

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load_all()

    def health(self) -> dict[str, Any]:
        return {
            "ok": self.loaded,
            "version": self.version,
            "models_dir": str(self.models_dir),
            "classification_loaded": (
                self.classification_model is not None
            ),
            "regression_loaded": (
                self.regression_model is not None
            ),
            "rules_loaded": len(
                self.rules_artifact.get("reglas", [])
            ),
            "catalog_products": len(self.catalog),
        }

    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()

        return {
            "version": self.version,
            "classification": self.classification_metadata,
            "regression": self.regression_metadata,
            "recommendation": {
                "algorithm": self.rules_artifact.get(
                    "algoritmo"
                ),
                "parameters": self.rules_artifact.get(
                    "parametros"
                ),
                "evaluation": self.rules_artifact.get(
                    "resumen_evaluacion"
                ),
                "rules_count": len(
                    self.rules_artifact.get("reglas", [])
                ),
            },
        }

    def predict_classification(
        self,
        values: dict[str, Any],
    ) -> dict[str, Any]:
        self._ensure_loaded()

        frame = pd.DataFrame(
            [[values[name] for name in CLASSIFICATION_FEATURES]],
            columns=CLASSIFICATION_FEATURES,
        )

        predicted_value = int(
            self.classification_model.predict(frame)[0]
        )

        probabilities = (
            self.classification_model.predict_proba(frame)[0]
        )

        classes = list(
            self.classification_model.classes_
        )

        try:
            late_index = classes.index(1)
            late_probability = float(
                probabilities[late_index]
            )
        except ValueError:
            late_probability = float(
                probabilities[-1]
            )

        label = (
            "TARDE"
            if predicted_value == 1
            else "A_TIEMPO"
        )

        action = (
            "Priorizar preparación y revisar reparto."
            if predicted_value == 1
            else "Continuar con la prioridad normal."
        )

        return {
            "clase": label,
            "valor_clase": predicted_value,
            "probabilidad_tarde": round(
                late_probability,
                6,
            ),
            "accion_sugerida": action,
            "modelo": self.classification_metadata.get(
                "modelo"
            ),
            "modelo_version": self.version,
        }

    def predict_regression(
        self,
        values: dict[str, Any],
    ) -> dict[str, Any]:
        self._ensure_loaded()

        frame = pd.DataFrame(
            [[values[name] for name in REGRESSION_FEATURES]],
            columns=REGRESSION_FEATURES,
        )

        prediction = float(
            self.regression_model.predict(frame)[0]
        )
        prediction = max(0.0, prediction)

        return {
            "pizzas_estimadas": int(
                round(prediction)
            ),
            "pizzas_estimadas_decimal": round(
                prediction,
                4,
            ),
            "unidad": self.regression_metadata.get(
                "unidad_salida",
                "pizzas por día",
            ),
            "accion_sugerida": (
                "Preparar insumos con base en el pronóstico "
                "y conservar un margen operativo."
            ),
            "modelo": self.regression_metadata.get(
                "modelo"
            ),
            "modelo_version": self.version,
        }

    def recommend(
        self,
        products: list[str],
        maximum: int = 5,
    ) -> dict[str, Any]:
        import hashlib
        import re

        self._ensure_loaded()

        cart = {
            str(product).strip()
            for product in products
            if str(product).strip()
        }

        try:
            limit = max(1, min(int(maximum), 10))
        except (TypeError, ValueError):
            limit = 5

        if not cart:
            return {
                "recomendaciones": [],
                "tipo_recomendacion": "sin_carrito",
                "mensaje": "El carrito estÃ¡ vacÃ­o.",
                "modelo_version": self.version,
            }

        def normalize(value: str) -> str:
            text = str(value or "").casefold().strip()
            text = text.replace('"', "")
            text = re.sub(
                r"[^a-zÃ¡Ã©Ã­Ã³ÃºÃ¼Ã±0-9.]+",
                " ",
                text,
            )
            return " ".join(text.split())

        def contains_any(value: str, words: set[str]) -> bool:
            normalized = normalize(value)
            return any(word in normalized for word in words)

        def is_extra(value: str) -> bool:
            return contains_any(
                value,
                {
                    " extra",
                    "extras",
                    "ingrediente",
                    "adicional",
                },
            )

        def is_beverage(value: str) -> bool:
            return contains_any(
                value,
                {
                    "coca cola",
                    "coca-cola",
                    "sprite",
                    "fanta",
                    "pepsi",
                    "manzanita",
                    "sidral",
                    "jarrito",
                    "boing",
                    "refresco",
                    "agua",
                    "600 ml",
                    "600ml",
                    "1.74 l",
                    "1.75 l",
                    "1.5 l",
                    "2 l",
                    "litro",
                },
            )

        def is_complement(value: str) -> bool:
            return contains_any(
                value,
                {
                    "papas",
                    "alitas",
                    "boneless",
                    "nugget",
                    "dedos",
                    "aros",
                    "snack",
                    "espagueti",
                    "pan de ajo",
                    "pan ajo",
                    "complemento",
                },
            )

        def is_pizza(value: str) -> bool:
            normalized = normalize(value)

            if is_beverage(value) or is_complement(value):
                return False

            return bool(
                re.search(
                    r"\b(individual|mediana|grande|jumbo)\b",
                    normalized,
                )
                or re.search(r"\b\d+\s*(pulgadas|pulgada)\b", normalized)
            )

        def collect_catalog_names(value: Any) -> set[str]:
            names: set[str] = set()

            if isinstance(value, str):
                cleaned = value.strip()

                if len(cleaned) >= 3:
                    names.add(cleaned)

                return names

            if isinstance(value, list):
                for item in value:
                    names.update(collect_catalog_names(item))

                return names

            if isinstance(value, dict):
                preferred_keys = {
                    "producto",
                    "nombre",
                    "name",
                    "item",
                    "producto_nombre",
                }

                for key, item in value.items():
                    if (
                        str(key).casefold() in preferred_keys
                        and isinstance(item, str)
                    ):
                        cleaned = item.strip()

                        if cleaned:
                            names.add(cleaned)

                    names.update(collect_catalog_names(item))

            return names

        cart_normalized = {
            normalize(product)
            for product in cart
        }

        cart_key = "|".join(sorted(cart_normalized))
        pizza_in_cart = any(is_pizza(product) for product in cart)


        # Cargar el catÃ¡logo real de productos. Algunas versiones
        # del runtime no conservan el catÃ¡logo como atributo, por
        # eso se lee directamente el artefacto de Paso 5.
        import json
        import os
        from pathlib import Path

        catalog_artifact = (
            getattr(self, "products_artifact", None)
            or getattr(self, "catalog_artifact", None)
            or getattr(self, "products", None)
            or {}
        )

        if not catalog_artifact:
            models_root = Path(
                os.environ.get(
                    "ML_MODELS_DIR",
                    "modelos",
                )
            )

            catalog_path = (
                models_root
                / "productos_recomendacion.json"
            )

            if catalog_path.exists():
                catalog_artifact = json.loads(
                    catalog_path.read_text(
                        encoding="utf-8-sig"
                    )
                )

        catalog_names = collect_catalog_names(
            catalog_artifact
        )

        # TambiÃ©n se incorporan nombres existentes en las reglas,
        # por si el artefacto de catÃ¡logo usa otra estructura.
        for rule in self.rules_artifact.get("reglas", []):
            catalog_names.update(
                str(product).strip()
                for product in rule.get("antecedentes", [])
                if str(product).strip()
            )
            catalog_names.update(
                str(product).strip()
                for product in rule.get("consecuentes", [])
                if str(product).strip()
            )

        def stable_value(product: str) -> float:
            digest = hashlib.sha256(
                f"{cart_key}|{normalize(product)}".encode("utf-8")
            ).hexdigest()

            return (
                int(digest[:12], 16)
                / float(0xFFFFFFFFFFFF)
            )

        def make_candidate(
            product: str,
            recommendation_type: str,
            rule: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            rule = rule or {}

            return {
                "producto": product,
                "support": float(rule.get("support", 0)),
                "confidence": float(rule.get("confidence", 0)),
                "lift": float(rule.get("lift", 0)),
                "tipo": recommendation_type,
            }

        selected: list[dict[str, Any]] = []
        selected_names: set[str] = set()

        def add_candidate(candidate: dict[str, Any]) -> None:
            normalized_product = normalize(candidate["producto"])

            if (
                not normalized_product
                or normalized_product in cart_normalized
                or normalized_product in selected_names
            ):
                return

            selected.append(candidate)
            selected_names.add(normalized_product)

        # Primera capa: reglas exactas del modelo.
        exact_candidates: list[
            tuple[tuple[float, float, float], dict[str, Any]]
        ] = []

        for rule in self.rules_artifact.get("reglas", []):
            antecedents = {
                normalize(product)
                for product in rule.get("antecedentes", [])
                if str(product).strip()
            }

            if (
                not antecedents
                or not antecedents.issubset(cart_normalized)
            ):
                continue

            for raw_product in rule.get("consecuentes", []):
                product = str(raw_product).strip()

                if not product or is_extra(product):
                    continue

                # Si hay pizza en el carrito, solo se aceptan
                # bebidas o complementos como recomendaciÃ³n.
                if (
                    pizza_in_cart
                    and not (
                        is_beverage(product)
                        or is_complement(product)
                    )
                ):
                    continue

                candidate = make_candidate(
                    product,
                    "exacta",
                    rule,
                )

                exact_candidates.append(
                    (
                        (
                            candidate["lift"],
                            candidate["confidence"],
                            candidate["support"],
                        ),
                        candidate,
                    )
                )

        exact_candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        for _, candidate in exact_candidates:
            add_candidate(candidate)

            if len(selected) >= limit:
                break

        # Segunda capa: respaldo complementario del catÃ¡logo.
        if len(selected) < limit and pizza_in_cart:
            beverages = [
                product
                for product in catalog_names
                if (
                    is_beverage(product)
                    and not is_extra(product)
                    and normalize(product) not in cart_normalized
                )
            ]

            complements = [
                product
                for product in catalog_names
                if (
                    is_complement(product)
                    and not is_extra(product)
                    and normalize(product) not in cart_normalized
                )
            ]

            def beverage_priority(product: str) -> tuple[float, float]:
                normalized = normalize(product)

                preferred = 0.0

                if "600 ml" in normalized or "600ml" in normalized:
                    preferred = 3.0
                elif (
                    "1.74 l" in normalized
                    or "1.75 l" in normalized
                ):
                    preferred = 2.5
                elif "2 l" in normalized or "litro" in normalized:
                    preferred = 2.0
                else:
                    preferred = 1.0

                return (
                    preferred,
                    stable_value(product),
                )

            beverages.sort(
                key=beverage_priority,
                reverse=True,
            )

            complements.sort(
                key=lambda product: stable_value(product),
                reverse=True,
            )

            # Prioridad: dos bebidas y despuÃ©s un complemento.
            for product in beverages[:2]:
                add_candidate(
                    make_candidate(
                        product,
                        "complementaria",
                    )
                )

                if len(selected) >= limit:
                    break

            if len(selected) < limit:
                for product in complements:
                    add_candidate(
                        make_candidate(
                            product,
                            "complementaria",
                        )
                    )

                    if len(selected) >= limit:
                        break

            # Completar con mÃ¡s bebidas si faltan espacios.
            if len(selected) < limit:
                for product in beverages[2:]:
                    add_candidate(
                        make_candidate(
                            product,
                            "complementaria",
                        )
                    )

                    if len(selected) >= limit:
                        break

        # Para carritos sin pizza se conserva una salida general
        # basada en productos principales de las reglas.
        if len(selected) < limit and not pizza_in_cart:
            general_candidates = []

            for rule in self.rules_artifact.get("reglas", []):
                for raw_product in rule.get("consecuentes", []):
                    product = str(raw_product).strip()

                    if (
                        not product
                        or is_extra(product)
                        or normalize(product) in cart_normalized
                    ):
                        continue

                    candidate = make_candidate(
                        product,
                        "general",
                        rule,
                    )

                    score = (
                        stable_value(product),
                        candidate["lift"],
                        candidate["confidence"],
                    )

                    general_candidates.append(
                        (score, candidate)
                    )

            general_candidates.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            for _, candidate in general_candidates:
                add_candidate(candidate)

                if len(selected) >= limit:
                    break

        if not selected:
            return {
                "recomendaciones": [],
                "tipo_recomendacion": "sin_resultado",
                "mensaje": "No hay productos complementarios disponibles.",
                "modelo_version": self.version,
            }

        response_type = (
            "exacta"
            if any(
                item.get("tipo") == "exacta"
                for item in selected
            )
            else (
                "complementaria"
                if pizza_in_cart
                else "general"
            )
        )

        return {
            "recomendaciones": selected[:limit],
            "tipo_recomendacion": response_type,
            "mensaje": (
                "Bebidas y complementos sugeridos para completar el pedido."
                if pizza_in_cart
                else
                "Productos sugeridos a partir de las asociaciones disponibles."
            ),
            "modelo_version": self.version,
        }
