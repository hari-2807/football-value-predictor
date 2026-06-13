.PHONY: help install notebooks app train clean

help:
	@echo ""
	@echo "  ⚽ FootballIQ — Commands"
	@echo "  ────────────────────────────────"
	@echo "  make install    Install all Python dependencies"
	@echo "  make notebooks  Open Jupyter in browser (port 8888)"
	@echo "  make train      Run all 3 notebooks non-interactively"
	@echo "  make app        Launch the Streamlit app (port 8501)"
	@echo "  make clean      Remove generated data and model files"
	@echo ""

install:
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"

notebooks:
	jupyter notebook notebooks/ \
		--port=8888 \
		--no-browser \
		--NotebookApp.token='' \
		--NotebookApp.password=''

train:
	@echo "Running Notebook 1..."
	jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=600 \
		notebooks/01_eda_and_cleaning.ipynb \
		--output notebooks/01_eda_and_cleaning.ipynb
	@echo "Running Notebook 2..."
	jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=600 \
		notebooks/02_feature_engineering.ipynb \
		--output notebooks/02_feature_engineering.ipynb
	@echo "Running Notebook 3..."
	jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=900 \
		notebooks/03_model_training.ipynb \
		--output notebooks/03_model_training.ipynb
	@echo "✓ Done. Models saved to models/"

app:
	PYTHONPATH=. streamlit run app/streamlit_app.py \
		--server.port=8501 \
		--server.enableCORS=false \
		--server.enableXsrfProtection=false

clean:
	rm -f data/processed/*.csv
	rm -f models/*.pkl
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "✓ Cleaned"