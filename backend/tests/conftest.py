import os


# Importing the agents initializes the SQLAlchemy engine during collection.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
