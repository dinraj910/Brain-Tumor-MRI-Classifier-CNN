# Contributing to Brain Tumor MRI Classifier

First off, thank you for considering contributing to Brain Tumor MRI Classifier! 🎉

## 🤝 How Can I Contribute?

### 🐛 Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples**
- **Describe the behavior you observed and expected**
- **Include screenshots if applicable**
- **Include your environment details** (OS, Python version, etc.)

### 💡 Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Use a clear and descriptive title**
- **Provide a detailed description of the suggested enhancement**
- **Explain why this enhancement would be useful**
- **List any alternative solutions you've considered**

### 🔧 Pull Requests

1. Fork the repo and create your branch from `main`
2. If you've added code that should be tested, add tests
3. Ensure your code follows the existing style
4. Update the documentation
5. Make sure your code lints
6. Issue the pull request!

## 📝 Code Style Guidelines

### Python Code
- Follow PEP 8 style guide
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and concise
- Add comments for complex logic

### Example:
```python
def preprocess_image(img_path):
    """
    Preprocess MRI image for model input.
    
    Args:
        img_path (str): Path to the image file
        
    Returns:
        numpy.ndarray: Preprocessed image array
    """
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, 0)
```

### Web Development
- Use semantic HTML
- Follow consistent CSS naming conventions
- Keep JavaScript modular and well-commented
- Ensure responsive design

## 🧪 Testing

- Write unit tests for new features
- Ensure all tests pass before submitting PR
- Test on multiple browsers (for web features)
- Test with different image formats

## 📚 Documentation

- Update README.md if needed
- Add docstrings to new functions
- Update comments for modified code
- Include examples for new features

## 🎯 Development Workflow

1. **Set up your environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. **Create a branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes and commit:**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```

4. **Push and create PR:**
   ```bash
   git push origin feature/your-feature-name
   ```

## 🏷️ Commit Message Guidelines

Use clear and meaningful commit messages:

- `Add:` for new features
- `Fix:` for bug fixes
- `Update:` for updates to existing features
- `Refactor:` for code refactoring
- `Docs:` for documentation changes
- `Style:` for formatting changes
- `Test:` for adding tests

Example: `Add: Grad-CAM visualization for model interpretability`

## 📋 Project Structure

```
brain-tumor-classifier/
├── models/              # Trained model files
├── notebooks/           # Jupyter notebooks
├── web/                # Flask web application
│   ├── app.py
│   ├── templates/
│   ├── static/
│   └── uploads/
├── requirements.txt
└── README.md
```

## 🙋 Questions?

Feel free to open an issue with the `question` label if you have any questions!

Thank you for contributing! 🌟
