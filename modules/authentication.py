"""
modules/authentication.py - User Authentication and Role-Based Access Control
=============================================================================
This module provides complete authentication and authorization functionality
for the LocalLens application:
- Bcrypt-based password hashing and verification
- User registration, login, and profile management
- Admin privilege verification, audit logging, and user management
- Streamlit session state integration for stateful user sessions
"""

import re
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

import bcrypt
import streamlit as st

from config import ADMIN_USERNAME, ADMIN_PASSWORD, ADMIN_EMAIL
from database.db import get_db
from database.models import User, AdminLog

logger = logging.getLogger(__name__)

# Regular expression for standard email format validation
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


# ---------------------------------------------------------------------------
# Password Hashing & Verification
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """
    Hash a plaintext password using bcrypt with a generated salt.

    Args:
        password: Plaintext password string.

    Returns:
        Hashed password string (UTF-8 decoded).

    Raises:
        ValueError: If password is empty or not a string.
    """
    if not password or not isinstance(password, str):
        raise ValueError("Password must be a non-empty string.")

    salt = bcrypt.gensalt(rounds=12)
    hashed_bytes = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed_bytes.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """
    Verify a plaintext password against a stored bcrypt hash.

    Args:
        password: The plaintext candidate password.
        password_hash: The stored bcrypt hash string.

    Returns:
        True if the password matches the hash, False otherwise.
    """
    if not password or not password_hash:
        return False

    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError) as e:
        logger.warning(f"Password verification encountered an error: {e}")
        return False


# ---------------------------------------------------------------------------
# User Registration, Login & Profile Management
# ---------------------------------------------------------------------------

def register_user(
    username: str,
    email: str,
    password: str,
    role: str = "user",
) -> Dict[str, Any]:
    """
    Validate credentials and register a new user account.

    Validations:
        - Username: minimum 3 characters, alphanumeric or underscores
        - Email: valid RFC-compliant format
        - Password: minimum 6 characters
        - Uniqueness: both username and email must not exist in DB

    Args:
        username: Desired username.
        email: User's contact email.
        password: Desired plaintext password.
        role: Account role, default is 'user' ('admin' also supported).

    Returns:
        Dict with keys:
            - success (bool)
            - user_id (int, optional)
            - message (str)
    """
    clean_username = (username or "").strip()
    clean_email = (email or "").strip().lower()

    # Input validations
    if len(clean_username) < 3:
        return {
            "success": False,
            "message": "Username must be at least 3 characters long.",
        }

    if not EMAIL_REGEX.match(clean_email):
        return {
            "success": False,
            "message": "Invalid email format. Please provide a valid email address.",
        }

    if not password or len(password) < 6:
        return {
            "success": False,
            "message": "Password must be at least 6 characters long.",
        }

    if role not in ("user", "admin"):
        role = "user"

    try:
        with get_db() as db:
            # Check for existing username (case-insensitive)
            existing_user = (
                db.query(User)
                .filter(User.username.ilike(clean_username))
                .first()
            )
            if existing_user:
                return {
                    "success": False,
                    "message": f"Username '{clean_username}' is already taken.",
                }

            # Check for existing email (case-insensitive)
            existing_email = (
                db.query(User)
                .filter(User.email.ilike(clean_email))
                .first()
            )
            if existing_email:
                return {
                    "success": False,
                    "message": f"Email '{clean_email}' is already registered.",
                }

            # Hash password and create User record
            pwd_hash = hash_password(password)
            new_user = User(
                username=clean_username,
                email=clean_email,
                password_hash=pwd_hash,
                role=role,
                is_active=True,
                created_at=datetime.utcnow(),
            )
            db.add(new_user)
            db.flush()  # Populate new_user.id
            user_id = new_user.id

        logger.info(f"User registered successfully: id={user_id}, username='{clean_username}', role='{role}'")
        return {
            "success": True,
            "user_id": user_id,
            "message": "Registration successful. You can now log in.",
        }

    except Exception as e:
        logger.error(f"Error during user registration: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Registration failed due to a server error: {e}",
        }


def login_user(username: str, password: str) -> Dict[str, Any]:
    """
    Authenticate a user by username and password.

    Updates the user's `last_login` timestamp upon successful authentication.

    Args:
        username: Username provided by the user.
        password: Plaintext password provided by the user.

    Returns:
        Dict with keys:
            - success (bool)
            - user (dict, optional): {id, username, email, role}
            - message (str)
    """
    clean_username = (username or "").strip()

    if not clean_username or not password:
        return {
            "success": False,
            "message": "Please provide both username and password.",
        }

    try:
        with get_db() as db:
            user = (
                db.query(User)
                .filter(User.username == clean_username)
                .first()
            )

            if not user:
                logger.warning(f"Login failed: username '{clean_username}' not found.")
                return {
                    "success": False,
                    "message": "Invalid username or password.",
                }

            if not user.is_active:
                logger.warning(f"Login rejected: account for user '{clean_username}' is deactivated.")
                return {
                    "success": False,
                    "message": "This account has been deactivated. Please contact an administrator.",
                }

            if not verify_password(password, user.password_hash):
                logger.warning(f"Login failed: incorrect password for user '{clean_username}'.")
                return {
                    "success": False,
                    "message": "Invalid username or password.",
                }

            # Update last_login
            user.last_login = datetime.utcnow()
            user_data = {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "role": user.role,
            }

        logger.info(f"User logged in successfully: id={user_data['id']}, username='{user_data['username']}'")
        return {
            "success": True,
            "user": user_data,
            "message": "Login successful.",
        }

    except Exception as e:
        logger.error(f"Error during login authentication: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Login failed due to an unexpected error: {e}",
        }


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """
    Fetch a user's details from the database by primary ID.
    Omits sensitive fields like password_hash.

    Args:
        user_id: Integer primary key of the user.

    Returns:
        Dictionary of user profile data or None if not found.
    """
    try:
        with get_db() as db:
            user = db.query(User).filter(User.id == user_id).first()
            if not user:
                return None
            return {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "role": user.role,
                "created_at": user.created_at.isoformat() if user.created_at else None,
                "last_login": user.last_login.isoformat() if user.last_login else None,
                "is_active": user.is_active,
            }
    except Exception as e:
        logger.error(f"Error fetching user by ID {user_id}: {e}")
        return None


def update_user_profile(
    user_id: int,
    email: Optional[str] = None,
    new_password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Update email and/or password for an existing user account.

    Args:
        user_id: ID of the user updating their profile.
        email: New email address (optional).
        new_password: New plaintext password (optional).

    Returns:
        Dict with keys:
            - success (bool)
            - message (str)
    """
    try:
        with get_db() as db:
            user = db.query(User).filter(User.id == user_id).first()
            if not user:
                return {"success": False, "message": "User not found."}

            # Update email if provided
            if email is not None:
                clean_email = email.strip().lower()
                if not EMAIL_REGEX.match(clean_email):
                    return {"success": False, "message": "Invalid email address format."}

                # Check if another user owns this email
                duplicate_email = (
                    db.query(User)
                    .filter(User.email.ilike(clean_email), User.id != user_id)
                    .first()
                )
                if duplicate_email:
                    return {
                        "success": False,
                        "message": "Email is already registered with another account.",
                    }
                user.email = clean_email

            # Update password if provided
            if new_password is not None:
                if len(new_password) < 6:
                    return {
                        "success": False,
                        "message": "New password must be at least 6 characters long.",
                    }
                user.password_hash = hash_password(new_password)

        logger.info(f"User profile updated successfully: id={user_id}")
        return {"success": True, "message": "Profile updated successfully."}

    except Exception as e:
        logger.error(f"Error updating user profile for ID {user_id}: {e}", exc_info=True)
        return {"success": False, "message": f"Failed to update profile: {e}"}


# ---------------------------------------------------------------------------
# Administrator Functions & Permissions
# ---------------------------------------------------------------------------

def ensure_admin_exists() -> None:
    """
    Check if an administrator account exists in the database.
    If no admin account is found, creates a default admin account using
    the credentials defined in config.py (ADMIN_USERNAME, ADMIN_PASSWORD, ADMIN_EMAIL).

    Typically invoked during application initialization.
    """
    try:
        with get_db() as db:
            admin_user = db.query(User).filter(User.role == "admin").first()
            if admin_user:
                logger.info(f"Administrator account already verified: '{admin_user.username}'")
                return

            # Check if user with ADMIN_USERNAME already exists as standard user
            existing_account = (
                db.query(User)
                .filter(User.username == ADMIN_USERNAME)
                .first()
            )

            if existing_account:
                existing_account.role = "admin"
                existing_account.password_hash = hash_password(ADMIN_PASSWORD)
                existing_account.is_active = True
                logger.info(f"Promoted existing account '{ADMIN_USERNAME}' to admin role.")
            else:
                default_admin = User(
                    username=ADMIN_USERNAME,
                    email=ADMIN_EMAIL,
                    password_hash=hash_password(ADMIN_PASSWORD),
                    role="admin",
                    is_active=True,
                    created_at=datetime.utcnow(),
                )
                db.add(default_admin)
                logger.info(f"Created default administrator account: '{ADMIN_USERNAME}' ({ADMIN_EMAIL})")

    except Exception as e:
        logger.error(f"Error ensuring admin account exists: {e}", exc_info=True)


def is_admin(user_id: int) -> bool:
    """
    Verify whether the specified user has active administrator privileges.

    Args:
        user_id: User's primary key.

    Returns:
        True if the user exists, is active, and has role='admin', else False.
    """
    if not user_id:
        return False
    try:
        with get_db() as db:
            user = db.query(User).filter(User.id == user_id).first()
            return bool(user and user.is_active and user.role == "admin")
    except Exception as e:
        logger.error(f"Error checking admin status for user_id {user_id}: {e}")
        return False


def log_admin_action(admin_id: int, action: str, details: str = "") -> None:
    """
    Record an administrative action in the AdminLog table for audit trailing.

    Args:
        admin_id: User ID of the performing administrator.
        action: Short name of the action performed (e.g. 'delete_business').
        details: Additional descriptive details or parameters.
    """
    try:
        with get_db() as db:
            log_entry = AdminLog(
                admin_id=admin_id,
                action=action,
                details=details,
                created_at=datetime.utcnow(),
            )
            db.add(log_entry)
        logger.info(f"Admin action logged: admin_id={admin_id}, action='{action}'")
    except Exception as e:
        logger.error(f"Failed to record admin log entry: {e}", exc_info=True)


def get_all_users(admin_id: int) -> List[Dict[str, Any]]:
    """
    Fetch a list of all registered users in the database.
    Restricted strictly to administrators.

    Args:
        admin_id: ID of the admin requesting the user list.

    Returns:
        List of user dictionaries (excluding password hashes), or empty list if unauthorized.
    """
    if not is_admin(admin_id):
        logger.warning(f"Unauthorized access attempt to get_all_users by user_id {admin_id}")
        return []

    try:
        with get_db() as db:
            users = db.query(User).order_by(User.id.asc()).all()
            return [
                {
                    "id": u.id,
                    "username": u.username,
                    "email": u.email,
                    "role": u.role,
                    "created_at": u.created_at.isoformat() if u.created_at else None,
                    "last_login": u.last_login.isoformat() if u.last_login else None,
                    "is_active": u.is_active,
                }
                for u in users
            ]
    except Exception as e:
        logger.error(f"Error retrieving user list for admin {admin_id}: {e}", exc_info=True)
        return []


def deactivate_user(admin_id: int, target_user_id: int) -> Dict[str, Any]:
    """
    Deactivate a user account (soft deactivation: is_active = False).
    Admin-only operation. Prevents deactivating self.

    Args:
        admin_id: ID of the performing admin.
        target_user_id: ID of the user to deactivate.

    Returns:
        Dict with keys:
            - success (bool)
            - message (str)
    """
    if not is_admin(admin_id):
        return {
            "success": False,
            "message": "Unauthorized. Administrator privileges required.",
        }

    if admin_id == target_user_id:
        return {
            "success": False,
            "message": "You cannot deactivate your own administrator account.",
        }

    try:
        with get_db() as db:
            target_user = db.query(User).filter(User.id == target_user_id).first()
            if not target_user:
                return {
                    "success": False,
                    "message": f"User with ID {target_user_id} not found.",
                }

            if not target_user.is_active:
                return {
                    "success": False,
                    "message": f"User '{target_user.username}' is already deactivated.",
                }

            target_user.is_active = False
            username = target_user.username

            # Audit log
            log_admin_action(
                admin_id=admin_id,
                action="deactivate_user",
                details=f"Deactivated user ID {target_user_id} ('{username}')",
            )

        logger.info(f"User {target_user_id} ('{username}') deactivated by admin {admin_id}")
        return {
            "success": True,
            "message": f"User '{username}' has been successfully deactivated.",
        }

    except Exception as e:
        logger.error(f"Error deactivating user {target_user_id}: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Failed to deactivate user: {e}",
        }


# ---------------------------------------------------------------------------
# Streamlit Session State Helpers
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    """
    Ensure all default authentication keys are present in Streamlit session state:
        - st.session_state.user = None
        - st.session_state.logged_in = False
        - st.session_state.role = 'guest'
    """
    if "user" not in st.session_state:
        st.session_state.user = None

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if "role" not in st.session_state:
        st.session_state.role = "guest"


def get_current_user() -> Optional[Dict[str, Any]]:
    """
    Retrieve the current logged-in user's information dictionary from session state.

    Returns:
        User dict if logged in, None otherwise.
    """
    init_session_state()
    return st.session_state.get("user")


def logout() -> None:
    """
    Clear authentication keys in Streamlit session state and reset to guest status.
    """
    init_session_state()
    st.session_state.user = None
    st.session_state.logged_in = False
    st.session_state.role = "guest"
    logger.info("User session logged out.")


def require_login() -> bool:
    """
    Enforce that a user is logged in to view a page.
    Displays a Streamlit warning message if unauthenticated.

    Returns:
        bool: True if user is logged in, False otherwise.
    """
    init_session_state()
    if not st.session_state.get("logged_in") or not st.session_state.get("user"):
        st.warning("🔒 Please log in to continue.")
        return False
    return True


def require_admin() -> bool:
    """
    Enforce that the current session belongs to an authenticated administrator.
    Displays a Streamlit error message if access is unauthorized.

    Returns:
        bool: True if the current user has admin role, False otherwise.
    """
    init_session_state()
    if (
        not st.session_state.get("logged_in")
        or st.session_state.get("role") != "admin"
        or not st.session_state.get("user")
    ):
        st.error("⛔ Access Denied. Administrator privileges are required to view this page.")
        return False
    return True
