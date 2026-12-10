import os


_JAPANESE_FONT_FILE_CANDIDATES = (
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\meiryob.ttc",
    r"C:\Windows\Fonts\YuGothR.ttc",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    "/System/Library/Fonts/AppleGothic.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/Library/Fonts/NotoSansCJKjp-Regular.otf",
)

_JAPANESE_FONT_FAMILY_CANDIDATES = (
    "Meiryo",
    "Yu Gothic",
    "MS Gothic",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Hiragino Maru Gothic ProN",
    "AppleGothic",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
    "IPAGothic",
)

_JAPANESE_FONT_PROPERTIES = None
_JAPANESE_FONT_SEARCHED = False


def get_japanese_font_properties():
    global _JAPANESE_FONT_PROPERTIES, _JAPANESE_FONT_SEARCHED

    if _JAPANESE_FONT_SEARCHED:
        return _JAPANESE_FONT_PROPERTIES

    _JAPANESE_FONT_SEARCHED = True
    from matplotlib import font_manager

    for font_path in _JAPANESE_FONT_FILE_CANDIDATES:
        if os.path.exists(font_path):
            _JAPANESE_FONT_PROPERTIES = font_manager.FontProperties(fname=font_path)
            return _JAPANESE_FONT_PROPERTIES

    for family in _JAPANESE_FONT_FAMILY_CANDIDATES:
        try:
            font_path = font_manager.findfont(family, fallback_to_default=False)
        except Exception:  # nosec B112
            continue
        if font_path and os.path.exists(font_path):
            _JAPANESE_FONT_PROPERTIES = font_manager.FontProperties(fname=font_path)
            return _JAPANESE_FONT_PROPERTIES

    return None


def apply_japanese_font(ax, font_properties):
    if font_properties is None:
        return

    ax.xaxis.label.set_fontproperties(font_properties)
    ax.yaxis.label.set_fontproperties(font_properties)
    ax.title.set_fontproperties(font_properties)
    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            text.set_fontproperties(font_properties)
