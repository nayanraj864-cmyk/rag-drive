"""Google Drive RAG service."""

import os
import sys

# On macOS, PyTorch and FAISS each bundle their own copy of the OpenMP threading
# library and crash when both start worker threads. One thread each avoids that.
# It must be set before either library is imported, so it lives here.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
