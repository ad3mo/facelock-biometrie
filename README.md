# FaceLock - Windows Facial Authentication System

FaceLock is a Python 3.10+ background application that uses real-time facial recognition to support automatic workstation locking behavior on Windows. It also provides an enrollment interface for local user registration.

## Features

- Real-time face detection and embedding-based authentication
- Automatic lock trigger after configurable absence timeout
- Local-only biometric processing
- Encrypted embedding storage in SQLite
- Enrollment UI for adding/removing users

## Project Structure

```text
facelock/
├── main.py
├── requirements.txt
├── config.py
├── data/
│   └── db/
│       └── facelock.db
├── modules/
│   ├── __init__.py
│   ├── camera_handler.py
│   ├── face_detector.py
│   ├── face_encoder.py
│   ├── face_authenticator.py
│   ├── system_controller.py
│   └── database.py
└── ui/
    ├── __init__.py
    └── enrollment_ui.py
```

## Installation

1. Ensure Python 3.10+ is installed.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Enroll users:

```bash
python main.py --enroll
```

2. Run FaceLock background loop:

```bash
python main.py
```

## Privacy by Design Choices

- **No photo persistence:** the application never writes raw face images to disk.
- **Template-based recognition:** only 128-d facial embeddings are used.
- **Encrypted biometrics at rest:** embeddings are encrypted using Fernet before database storage.
- **Local processing only:** camera, detection, encoding, and matching all run on-device.
- **Right to be forgotten:** enrolled users can be deleted via UI/database methods.
