"""Google Cloud Translation adapter (optional path).

The local models run with no credentials. For production-grade coverage of
100+ languages, the same `translate()` surface maps onto Google Cloud
Translation:

    pip install google-cloud-translate
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json

    from nmt.cloud import CloudTranslator
    tr = CloudTranslator()
    tr.translate("the red book", target="fr")   # -> "le livre rouge"
"""

from __future__ import annotations

from typing import List


class CloudTranslator:
    def __init__(self, project: str | None = None) -> None:
        try:
            from google.cloud import translate_v3  # type: ignore
        except Exception as exc:  # pragma: no cover - needs SDK
            raise RuntimeError(
                "google-cloud-translate not installed. Run "
                "`pip install google-cloud-translate` and set "
                "GOOGLE_APPLICATION_CREDENTIALS to use the Cloud path."
            ) from exc
        self._v3 = translate_v3
        self._client = translate_v3.TranslationServiceClient()
        self._project = project

    def translate(self, text: str, target: str = "fr",
                  source: str = "en") -> str:  # pragma: no cover - needs creds
        parent = f"projects/{self._project}/locations/global"
        resp = self._client.translate_text(request={
            "parent": parent, "contents": [text],
            "mime_type": "text/plain",
            "source_language_code": source, "target_language_code": target,
        })
        return resp.translations[0].translated_text


def cloud_available() -> bool:
    try:
        import google.cloud.translate_v3  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False
