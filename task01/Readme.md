# Task01
---

## Table of Contents

- [Project Overview](#project-overview)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Development](#development)
- [Testing](#testing)
- [Linting & Formatting](#linting--formatting)
- [Contributing](#contributing)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Contact](#contact)

---

## Project Overview

This repository contains tools and example code to fine-tune GPT-2 using parameter-efficient fine-tuning (LoRA) on the UltraChat dataset (HuggingFaceH4/ultrachat_200k). The main training script, [finetune_gpt2.py](/home/tanishq/task01/finetune_gpt2.py), performs the following high-level steps:

- Loads the UltraChat dataset (train_sft split) and formats chat messages into a single text stream (User / Assistant pairs).
- Tokenizes the text using GPT-2's tokenizer and groups tokens into fixed-size blocks for language modeling.
- Loads a pretrained GPT-2 model and wraps it with PEFT/LoRA to enable efficient fine-tuning (only a small set of LoRA parameters are trained).
- Trains using Hugging Face's Trainer with gradient accumulation and mixed precision settings where available, then saves the resulting model and tokenizer to disk.

The project is intended for researchers and engineers who want a compact example of fine-tuning a causal LM with LoRA on a chat-style dataset. It is minimal by design so it can be adapted or extended for other models, datasets, or training configurations.



## Requirements

List the tools and versions required to work with this project. Example:

- Git (optional)
- Node.js >= 14 (if the project uses Node)
- Python >= 3.8 (if the project uses Python)
- Docker (optional)

If the repository contains a `package.json`, run `npm install` after cloning. If it contains `requirements.txt`, run `pip install -r requirements.txt`.


## Quick Start

1. Clone the repository:

   git clone <repo-url> task01
   cd task01

2. Install dependencies (choose the appropriate command for this project):

- Node.js/npm:

  npm install

- Python:

  python -m venv .venv
  source .venv/bin/activate  # Unix/macOS
  .\.venv\Scripts\activate   # Windows (PowerShell)
  pip install -r requirements.txt

3. Run the project (example commands):

- Node.js:

  npm start

- Python:

  python main.py

Adjust the command above to match the project's real entrypoint.


## Project Structure

A common layout; adapt as needed for this repository:

- src/            - Source code
- tests/          - Unit and integration tests
- scripts/        - Helper scripts
- docs/           - Documentation
- .github/        - CI and GitHub workflows
- README.md       - This file


## Usage

Document how to use the project, including example commands, configuration files, environment variables and sample inputs/outputs.

Example:

  export CONFIG_PATH=./config/local.json
  npm run start


## Development

Notes for contributors and developers:

- Create a new branch for each feature or bugfix: `git checkout -b feature/your-feature`
- Keep commits small and focused
- Open a pull request and request reviews


## Testing

Describe how to run tests for the project. Example:

- Node.js (Jest/Mocha):

  npm test

- Python (pytest):

  pytest

Add guidance on writing tests and the expected test coverage standards if applicable.


## Linting & Formatting

If linters or formatters are used, include how to run them locally. Example:

- ESLint (Node):

  npm run lint

- Black + Flake8 (Python):

  black .
  flake8


## Contributing

If you want to contribute, please follow these steps:

1. Fork the repository (if applicable)
2. Create a branch with a descriptive name
3. Run tests and linters locally
4. Open a pull request describing your changes

If there are contribution guidelines or a CODE_OF_CONDUCT, link them here.


## Troubleshooting

Common issues and fixes. Example:

- "Missing dependency" — check that you installed dependencies with `npm install` or `pip install -r requirements.txt`.
- "Port already in use" — change the configured port or stop the process using it.


## License

Specify the project's license here (for example, MIT). If no license file is present, add one or update this section with the chosen license.


## Contact

Maintainer: Your name or team

For questions, open an issue or contact the maintainer listed above.


---

Update this README to reflect the specifics of this repository (language, entrypoint, commands and any CI steps).