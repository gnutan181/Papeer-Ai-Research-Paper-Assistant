from typing import Any, Literal, get_args

from pydantic import BaseModel, field_validator

AssetType = Literal["chart", "diagram", "photograph", "table_image", "equation", "other"]


def _texts(value: Any) -> list[str]:
    """Models answer a list field with a string, an object or objects in a list."""
    if value is None or value == "":
        return []
    if isinstance(value, dict):
        return [f"{key}: {', '.join(_texts(item))}" for key, item in value.items() if _texts(item)]
    if isinstance(value, list):
        return [text for item in value if (text := "; ".join(_texts(item)))]
    return [str(value)]


class FigureAnalysis(BaseModel):
    asset_type: AssetType
    summary: str
    visible_text: list[str] = []
    axes: list[str] = []
    legend_items: list[str] = []
    visible_values: list[str] = []
    trends: list[str] = []
    relationships: list[str] = []
    conclusion: str = ""
    uncertainties: list[str] = []

    @field_validator("asset_type", mode="before")
    @classmethod
    def _known_type(cls, value: Any) -> Any:
        """A kind the list does not name, such as "heatmap", is still a figure."""
        if not isinstance(value, str):
            return value
        name = value.strip().lower().replace(" ", "_")
        return name if name in get_args(AssetType) else "other"

    @field_validator("summary", "conclusion", mode="before")
    @classmethod
    def _one_text(cls, value: Any) -> str:
        return " ".join(_texts(value))

    @field_validator(
        "visible_text", "axes", "legend_items", "visible_values", "trends",
        "relationships", "uncertainties", mode="before",
    )
    @classmethod
    def _list_of_texts(cls, value: Any) -> list[str]:
        return _texts(value)
