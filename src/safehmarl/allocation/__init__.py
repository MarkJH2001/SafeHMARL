"""Task allocation for cooperative spacecraft inspection."""

GNN = "execution-aware"
BASELINES = ("hungarian", "compatibility", "da")
METHODS = (GNN, *BASELINES)
