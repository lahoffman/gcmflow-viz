"""Cluster colours and groups, taken from the "Front Groups" summary figure."""

#: Group name -> clusters, in the figure's order.
GROUPS = {
    "Western boundary current": [16, 22],
    "Subpolar, temperature driven": [4, 9, 13],
    "Subpolar, salinity driven": [10, 3, 8],
    "Tropics": [11, 12, 15, 18, 14, 25],
    "Coastal": [17, 21, 23, 24, 26],
    "Strong density gradient, subtropics": [1, 6],
    "Greenland shelf": [19],
    "Weak density gradient": [0, 5, 2],
}

CLUSTER_COLORS = {
    0: "#566371", 1: "#214f9c", 2: "#3c7e9a", 3: "#2d7cba", 4: "#b31b2e",
    5: "#8797a7", 6: "#a7771f", 8: "#6b3f9b", 9: "#d66351", 10: "#c39002",
    11: "#3d9cd5", 12: "#d9a503", 13: "#e08418", 14: "#5bae62", 15: "#1c7938",
    16: "#f46f45", 17: "#1b1b6f", 18: "#2f8b58", 19: "#b261c0", 21: "#026e5c",
    22: "#800202", 23: "#43ab5e", 24: "#8d520c", 25: "#8d9f3c", 26: "#80bc43",
}

#: Clusters the figure does not show (7, 20, noise).
OTHER_COLOR = "#9e9e9e"


def color(cluster: int) -> str:
    return CLUSTER_COLORS.get(int(cluster), OTHER_COLOR)


def group_of(cluster: int) -> str:
    for name, members in GROUPS.items():
        if int(cluster) in members:
            return name
    return "Not in the figure"


def ordered(clusters) -> list[int]:
    """Clusters sorted by group (figure order), ungrouped ones last."""
    present = {int(c) for c in clusters}
    out = [c for members in GROUPS.values() for c in members if c in present]
    return out + sorted(present - set(out))
