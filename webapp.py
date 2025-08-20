"""
Vehicle Detection System - A Flask web application for detecting overloaded vehicles,
overcrowded bikes, and performing license plate recognition.

This application uses YOLOv11L models for vehicle detection and OCR for plate recognition.
It provides user authentication, admin capabilities, and notification systems.
"""

from flask import Flask, render_template, request, url_for, send_from_directory, abort, Response, session, redirect, jsonify, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import os
import cv2
import torch
import numpy as np
import re
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import easyocr
import pytesseract
import logging
from datetime import datetime
from threading import Lock
import time
from collections import Counter
from dotenv import load_dotenv
import threading
import mimetypes
import json

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DB_URI', 'mysql+pymysql://root:@localhost/vehicle_db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-secret-key-here')
db = SQLAlchemy(app)

# Define constants for file paths
UPLOAD_FOLDER = os.path.join('static', 'uploads')
RESULTS_FOLDER = os.path.join('static', 'results')
OCR_FOLDER = os.path.join('static', 'ocr_results')
DEBUG_FOLDER = os.path.join('static', 'debug')

#------------------------------------------------------------------------------
# Database Models
#------------------------------------------------------------------------------

class User(db.Model):
    """User model for authentication and role management."""
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)
    role = db.Column(db.String(20), default='user')


class DetectionLog(db.Model):
    """Model for storing vehicle detection records."""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    plate_number = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    image_path = db.Column(db.String(255), nullable=True)
    video_path = db.Column(db.String(255), nullable=True)
    status = db.Column(db.String(20), nullable=False, default='pending')
    location = db.Column(db.String(100), nullable=True)
    violation_type = db.Column(db.String(50), nullable=False, default='overloaded')
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    is_read = db.Column(db.Boolean, default=False)  # Flag for notifications

    user = db.relationship('User', backref='detections')


class Notification(db.Model):
    """Model for user notifications."""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    detection_id = db.Column(db.Integer, db.ForeignKey('detection_log.id'), nullable=True)
    message = db.Column(db.String(255), nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    is_read = db.Column(db.Boolean, default=False)

    user = db.relationship('User', backref='notifications')
    detection = db.relationship('DetectionLog', backref='notifications')

#------------------------------------------------------------------------------
# Auth Decorators
#------------------------------------------------------------------------------

def login_required(role="user"):
    """Decorator to restrict access to authenticated users with specific roles."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                return redirect(url_for('login'))
            user = User.query.get(session['user_id'])
            if user.role != role and role != "any" and user.role != "admin":
                abort(403)
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def admin_required(f):
    """Decorator to restrict access to admin users only."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if user.role != "admin":
            abort(403)
        return f(*args, **kwargs)
    return decorated_function

#------------------------------------------------------------------------------
# Authentication Routes
#------------------------------------------------------------------------------

# Define template constants
REGISTER_TEMPLATE = 'auth/register.html'

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration endpoint with improved error handling."""
    # Initialize these values for the base template
    notifications = []
    unread_count = 0
    
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])
        
        # Check if username or email already exists
        existing_user_by_name = User.query.filter_by(username=username).first()
        existing_user_by_email = User.query.filter_by(email=email).first()
        
        if existing_user_by_name:
            flash('Username already exists. Please choose a different username.', 'danger')
            return render_template(REGISTER_TEMPLATE, 
                                  notifications=notifications,
                                  unread_count=unread_count)
            
        if existing_user_by_email:
            flash('Email already registered. Please use a different email address.', 'danger')
            return render_template(REGISTER_TEMPLATE,
                                  notifications=notifications,
                                  unread_count=unread_count)
        
        # Check if this is the first user (make them admin)
        if User.query.count() == 0:
            role = 'admin'
        else:
            role = 'user'
            
        try:
            new_user = User(username=username, email=email, password=password, role=role)
            db.session.add(new_user)
            db.session.commit()
            flash('Account created successfully! You can now log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            logger.error(f"Registration error: {str(e)}")
            flash('An error occurred during registration. Please try again.', 'danger')
            
    return render_template(REGISTER_TEMPLATE, 
                          notifications=notifications,
                          unread_count=unread_count)


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login endpoint with improved error handling."""
    # Initialize these values for the base template
    notifications = []
    unread_count = 0
    
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_role'] = user.role
            flash('Login successful! Welcome back.', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password. Please try again.', 'danger')
    
    return render_template('auth/login.html', 
                          notifications=notifications, 
                          unread_count=unread_count)


@app.route('/logout')
def logout():
    """User logout endpoint."""
    session.pop('user_id', None)
    session.pop('user_role', None)
    return redirect(url_for('handle_requests'))

#------------------------------------------------------------------------------
# Main Application Routes
#------------------------------------------------------------------------------

@app.route('/dashboard')
@login_required()
def dashboard():
    """Main dashboard view for users."""
    user_id = session['user_id']
    user = User.query.get(user_id)
    
    # Get notifications
    notifications = Notification.query.filter_by(user_id=user_id, is_read=False).order_by(Notification.timestamp.desc()).limit(5).all()
    unread_count = len(notifications)
    
    # For regular users, show only their detections
    if user.role == 'user':
        total_detections = DetectionLog.query.filter_by(user_id=user_id).count()
        recent_detections = DetectionLog.query.filter_by(user_id=user_id)\
            .order_by(DetectionLog.timestamp.desc())\
            .limit(5)\
            .all()
    # For admins, show all detections
    else:
        total_detections = DetectionLog.query.count()
        recent_detections = DetectionLog.query\
            .order_by(DetectionLog.timestamp.desc())\
            .limit(5)\
            .all()
    
    return render_template('dashboard.html', 
                          total_detections=total_detections,
                          recent_detections=recent_detections,
                          notifications=notifications,
                          unread_count=unread_count,
                          user_role=user.role)


@app.route('/detection-records')
@login_required()
def detection_records():
    """View and filter detection records."""
    page = request.args.get('page', 1, type=int)
    plate_filter = request.args.get('plate', '')
    date_filter = request.args.get('date', '')
    location_filter = request.args.get('location', '')
    violation_filter = request.args.get('violation', '')    
    user_id = session['user_id']
    user = User.query.get(user_id)
    
    # Get notification data
    notifications, unread_count = _get_notification_data(user_id)
    
    # For regular users, show only their detections
    if user.role == 'user':
        query = DetectionLog.query.filter_by(user_id=user_id)
    # For admins, show all detections
    else:
        query = DetectionLog.query
        
        # Add user filter for admins if specified
        user_filter = request.args.get('user', '')
        if user_filter:
            query = query.join(User).filter(User.username.ilike(f'%{user_filter}%'))
    
    if plate_filter:
        query = query.filter(DetectionLog.plate_number.ilike(f'%{plate_filter}%'))
    if date_filter:
        query = query.filter(db.func.date(DetectionLog.timestamp) == date_filter)
    if location_filter:
        query = query.filter(DetectionLog.location.ilike(f'%{location_filter}%'))
    if violation_filter:
        query = query.filter(DetectionLog.violation_type == violation_filter)
    
    detections = query.order_by(DetectionLog.timestamp.desc()).paginate(page=page, per_page=10)
    current_user = User.query.get(user_id)
    
    # Get all users for admin filter dropdown
    all_users = User.query.all() if user.role == 'admin' else None
    
    violation_types = db.session.query(DetectionLog.violation_type)\
                     .distinct()\
                     .order_by(DetectionLog.violation_type)\
                     .all()
    violation_types = [v[0] for v in violation_types]

    return render_template('detection_records.html', 
                          detections=detections,
                          current_user=current_user,
                          all_users=all_users,
                          user_role=user.role,
                          notifications=notifications,
                          unread_count=unread_count)


@app.route('/update-status/<int:detection_id>', methods=['POST'])
@login_required()
def update_status(detection_id):
    """Update the approval status of a detection."""
    detection = DetectionLog.query.get_or_404(detection_id)
    user = User.query.get(session['user_id'])
    
    # Check if the detection belongs to the current user or if the user is an admin
    if detection.user_id != session['user_id'] and user.role != 'admin':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    # Update status
    detection.status = 'approved' if detection.status == 'pending' else 'pending'
    db.session.commit()
    
    # Create notification for status change
    if user.role == 'admin' and detection.user_id != session['user_id']:
        create_notification(
            detection.user_id, 
            f"Your detection for plate {detection.plate_number} has been {detection.status} by an admin.", 
            detection.id
        )
    
    return jsonify({
        'success': True, 
        'new_status': detection.status
    })


@app.route('/', methods=['GET', 'POST'])
def handle_requests():
    """Main entry point - handles both the index page and upload submissions."""
    if request.method == 'POST':
        if 'user_id' not in session:
            return redirect(url_for('login'))
        # Process upload and return directly to dashboard with results
        return _process_upload()
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    # Initialize these values for the base template when showing the index page
    notifications = []
    unread_count = 0
    return render_template('index.html', 
                          notifications=notifications,
                          unread_count=unread_count)

#------------------------------------------------------------------------------
# Notification Routes
#------------------------------------------------------------------------------

@app.route('/get-notifications', methods=['GET'])
@login_required()
def get_notifications():
    """AJAX endpoint to fetch notifications."""
    user_id = session['user_id']
    notifications = Notification.query.filter_by(user_id=user_id, is_read=False).order_by(Notification.timestamp.desc()).limit(5).all()
    
    notification_list = []
    for notification in notifications:
        notification_list.append({
            'id': notification.id,
            'message': notification.message,
            'timestamp': notification.timestamp.strftime('%Y-%m-%d %H:%M'),
            'detection_id': notification.detection_id if notification.detection_id else None
        })
    
    unread_count = len(notifications)
    
    return jsonify({
        'notifications': notification_list,
        'unread_count': unread_count
    })


@app.route('/mark-notification-read/<int:notification_id>', methods=['POST'])
@login_required()
def mark_notification_read(notification_id):
    """Mark a single notification as read."""
    notification = Notification.query.get_or_404(notification_id)
    
    # Check if notification belongs to user
    if notification.user_id != session['user_id']:
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    notification.is_read = True
    db.session.commit()
    
    return jsonify({'success': True})


@app.route('/mark-all-notifications-read', methods=['POST'])
@login_required()
def mark_all_notifications_read():
    """Mark all user notifications as read."""
    user_id = session['user_id']
    unread_notifications = Notification.query.filter_by(user_id=user_id, is_read=False).all()
    
    for notification in unread_notifications:
        notification.is_read = True
    
    db.session.commit()
    
    return jsonify({'success': True})

#------------------------------------------------------------------------------
# Admin Routes
#------------------------------------------------------------------------------

@app.route('/admin')
@admin_required
def admin_dashboard():
    """Admin dashboard with analytics."""
    user_id = session['user_id']
    
    # Get notification data
    notifications, unread_count = _get_notification_data(user_id)
    
    # Get counts and stats for admin dashboard
    total_users = User.query.count()
    total_detections = DetectionLog.query.count()
    pending_detections = DetectionLog.query.filter_by(status='pending').count()
    approved_detections = DetectionLog.query.filter_by(status='approved').count()
    


    # Get recent detections
    recent_detections = DetectionLog.query.order_by(DetectionLog.timestamp.desc()).limit(10).all()
    
    # Get location statistics
    locations = db.session.query(
        DetectionLog.location, 
        db.func.count(DetectionLog.id).label('count')
    ).group_by(DetectionLog.location).order_by(db.func.count(DetectionLog.id).desc()).limit(5).all()
    
    # Get user statistics
    user_stats = db.session.query(
        User.username,
        db.func.count(DetectionLog.id).label('detection_count')
    ).join(DetectionLog, User.id == DetectionLog.user_id).group_by(User.username).order_by(db.func.count(DetectionLog.id).desc()).limit(5).all()
    
    return render_template('admin/dashboard.html',
                          total_users=total_users,
                          total_detections=total_detections,
                          pending_detections=pending_detections,
                          approved_detections=approved_detections,
                          recent_detections=recent_detections,
                          locations=locations,
                          user_stats=user_stats,
                          notifications=notifications,
                          unread_count=unread_count)


@app.route('/admin/users')
@admin_required
def admin_users():
    """User management interface for admins."""
    user_id = session['user_id']
    
    # Get notification data
    notifications, unread_count = _get_notification_data(user_id)
    
    page = request.args.get('page', 1, type=int)
    search = request.args.get('search', '')
    
    query = User.query
    if search:
        query = query.filter(
            User.username.ilike(f'%{search}%') | 
            User.email.ilike(f'%{search}%')
        )
    
    users = query.paginate(page=page, per_page=10)
    
    return render_template('admin/users.html', 
                          users=users, 
                          search=search,
                          notifications=notifications,
                          unread_count=unread_count)
@app.route('/admin/update-user-role/<int:user_id>', methods=['POST'])
@admin_required
def update_user_role(user_id):
    """API endpoint for admins to change a user's role."""
    user = User.query.get_or_404(user_id)
    role = request.json.get('role')
    
    if role not in ['user', 'admin']:
        return jsonify({'success': False, 'message': 'Invalid role'}), 400
    
    user.role = role
    db.session.commit()
    
    return jsonify({'success': True})


@app.route('/admin/user-detections/<int:user_id>')
@admin_required
def admin_user_detections(user_id):
    """API endpoint to get a user's detections for the admin panel."""
    try:
        detections = DetectionLog.query.filter_by(user_id=user_id).order_by(DetectionLog.timestamp.desc()).limit(10).all()
        
        detection_list = []
        for detection in detections:
            detection_list.append({
                'id': detection.id,
                'timestamp': detection.timestamp.strftime('%Y-%m-%d %H:%M'),
                'plate_number': detection.plate_number,
                'location': detection.location,
                'violation_type': detection.violation_type,
                'status': detection.status
            })
        
        return jsonify({
            'success': True,
            'detections': detection_list
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        })

#------------------------------------------------------------------------------
# Camera/Webcam Routes
#------------------------------------------------------------------------------

@app.route('/webcam_feed')
@login_required()
def webcam_feed_page():
    """Render the webcam page."""
    # Pass user role for proper UI rendering
    user_id = session['user_id']
    user = User.query.get(user_id)
    
    # Get notifications for navbar
    notifications = Notification.query.filter_by(user_id=user_id, is_read=False).order_by(Notification.timestamp.desc()).limit(5).all()
    unread_count = len(notifications)
    
    return render_template('webcam.html', 
                          user_role=user.role,
                          notifications=notifications,
                          unread_count=unread_count)


@app.route('/video_feed')
@login_required()
def video_feed():
    """Route to serve the processed video feed."""
    return Response(_gen_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')
                   

@app.route('/stop_camera')
@login_required()
def stop_camera():
    """Stop the camera stream."""
    global camera, is_camera_active
    
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
        is_camera_active = False
        
    return redirect(url_for('dashboard'))

#------------------------------------------------------------------------------
# Download Routes
#------------------------------------------------------------------------------

@app.route('/download/result/<filename>')
@login_required()
def download_result(filename):
    """Download processed image."""
    try:
        return send_from_directory(RESULTS_FOLDER, filename, as_attachment=True)
    except Exception as e:
        logger.error(f"Download failed: {str(e)}")
        abort(404)


@app.route('/download/text/<filename>')
@login_required()
def download_text(filename):
    """Download OCR text file."""
    try:
        return send_from_directory(OCR_FOLDER, filename, as_attachment=True)
    except Exception as e:
        logger.error(f"Text download failed: {str(e)}")
        abort(404)

#------------------------------------------------------------------------------
# Helper Functions
#------------------------------------------------------------------------------

def create_notification(user_id, message, detection_id=None):
    """Create and save a notification for a user."""
    notification = Notification(
        user_id=user_id,
        detection_id=detection_id,
        message=message
    )
    db.session.add(notification)
    db.session.commit()
    return notification


def _get_notification_data(user_id):
    """Helper function to get notification data for templates."""
    # Get notifications for navbar
    notifications = Notification.query.filter_by(user_id=user_id, is_read=False).order_by(Notification.timestamp.desc()).limit(5).all()
    unread_count = len(notifications)
    return notifications, unread_count


def _error_response(message):
    """Return error template with message."""
    logger.error(message)
    # Initialize these values for the base template
    notifications = []
    unread_count = 0
    return render_template('index.html', 
                          error=message,
                          notifications=notifications,
                          unread_count=unread_count)

#------------------------------------------------------------------------------
# Image Processing Functions
#------------------------------------------------------------------------------

def _preprocess_plate(plate_img):
    """Preprocess a license plate image for better OCR results."""
    try:
        h, w = plate_img.shape[:2]
        if h < 50 or w < 100:
            plate_img = cv2.resize(plate_img, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(clahe_img, None, 10, 7, 21)
        thresh = cv2.adaptiveThreshold(denoised, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        processed = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        return processed
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        return plate_img


def _perform_ocr(plate_img, debug_id):
    """
    Advanced OCR function to extract license plate text using multiple methods.
    Refactored to reduce cognitive complexity.
    """
    try:
        orig_path = os.path.join(DEBUG_FOLDER, f"{debug_id}_original.jpg")
        cv2.imwrite(orig_path, plate_img)
        processed_imgs = _ocr_preprocess_images(plate_img, debug_id)
        tess_results = _ocr_tesseract(processed_imgs, plate_img)
        easy_results = _ocr_easyocr(processed_imgs, plate_img)
        results = tess_results + easy_results
        _ocr_save_results(results, debug_id)
        return _ocr_select_result(results)
    except Exception as e:
        logger.error(f"OCR processing error: {str(e)}")
        return "UNKNOWN"

def _ocr_preprocess_images(plate_img, debug_id):
    """Preprocess plate image and return dict of processed images."""
    h, w = plate_img.shape[:2]
    if h < 50 or w < 100:
        plate_img = cv2.resize(plate_img, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, thresh1 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh2 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                    cv2.THRESH_BINARY_INV, 11, 2)
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
    edges = cv2.Canny(denoised, 100, 200)
    dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))
    debug_images = {
        "gray": enhanced,
        "thresh1": thresh1,
        "thresh2": thresh2,
        "edges": dilated
    }
    for name, img in debug_images.items():
        path = os.path.join(DEBUG_FOLDER, f"{debug_id}_{name}.jpg")
        cv2.imwrite(path, img)
    return debug_images

def _ocr_tesseract(debug_images, plate_img):
    """Run tesseract OCR on all processed images and original."""
    tess_configs = [
        r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 9 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 11 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
        r'--oem 3 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-',
    ]
    results = []
    for img_name, img in debug_images.items():
        for config in tess_configs:
            try:
                text = pytesseract.image_to_string(img, config=config).strip()
                if text:
                    logger.info(f"Tesseract ({img_name}, {config}): {text}")
                    results.append(text)
            except Exception as e:
                logger.error(f"Tesseract error ({img_name}, {config}): {str(e)}")
    for config in tess_configs:
        try:
            text = pytesseract.image_to_string(plate_img, config=config).strip()
            if text:
                logger.info(f"Tesseract (original, {config}): {text}")
                results.append(text)
        except Exception as e:
            logger.error(f"Tesseract error (original, {config}): {str(e)}")
    return results

def _ocr_easyocr(debug_images, plate_img):
    """Run EasyOCR on original and enhanced images."""
    results = []
    try:
        easy_results = reader.readtext(
            plate_img,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ',
            detail=0,
            paragraph=False
        )
        enhanced = debug_images.get("gray", None)
        easy_results2 = []
        if enhanced is not None:
            easy_results2 = reader.readtext(
                enhanced,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ',
                detail=0,
                paragraph=False
            )
        if easy_results:
            logger.info(f"EasyOCR (original): {easy_results}")
            results.extend(easy_results)
        if easy_results2:
            logger.info(f"EasyOCR (enhanced): {easy_results2}")
            results.extend(easy_results2)
    except Exception as e:
        logger.error(f"EasyOCR error: {str(e)}")
    return results

def _ocr_save_results(results, debug_id):
    """Save all raw OCR results to debug file."""
    try:
        with open(os.path.join(DEBUG_FOLDER, f"{debug_id}_ocr_results.txt"), 'w') as f:
            for i, res in enumerate(results):
                f.write(f"Result {i+1}: {res}\n")
    except Exception as e:
        logger.error(f"Failed to save OCR results: {str(e)}")

def _ocr_select_result(results):
    """Process and select the best OCR result."""
    if not results:
        logger.warning("No OCR results found")
        return "UNKNOWN"
    cleaned_results = []
    for result in results:
        cleaned = re.sub(r'[^A-Z0-9\-]', '', result.upper())
        if not cleaned:
            continue
        pattern_match = re.search(r'\d{2}-\d{3}-\d{2}', cleaned)
        if pattern_match:
            return pattern_match.group(0)
        if 5 <= len(cleaned) <= 12:
            cleaned_results.append(cleaned)
    if cleaned_results:
        counts = Counter(cleaned_results)
        most_common = counts.most_common(1)[0][0]
        return most_common
    all_digits = []
    for result in results:
        digits = re.findall(r'\d+', result)
        all_digits.extend(digits)
    if len(all_digits) >= 3:
        reconstructed = f"{all_digits[0][:2]}-{all_digits[1][:3]}-{all_digits[2][:2]}"
        return reconstructed
    results.sort(key=len, reverse=True)
    if results and len(results[0]) >= 4:
        return re.sub(r'[^A-Z0-9\-]', '', results[0].upper())
    return "UNKNOWN"


def _try_template_matching():
    """Alternative plate recognition approach using template matching."""
    # Placeholder: return None to skip or add logic for template matching if needed
    return None


def _validate_plate(text):
    """Validate and clean license plate text."""
    if not text or text == "UNKNOWN":
        return "UNKNOWN"
    # Basic cleanup and validation (you can enhance this)
    cleaned = re.sub(r'[^A-Z0-9-]', '', text.upper())
    return cleaned if 5 <= len(cleaned) <= 12 else "UNKNOWN"


def _validate_plate_candidate(text):
    """Wrapper for plate validation."""
    return _validate_plate(text)

#------------------------------------------------------------------------------
# Detection Pipeline Functions
#------------------------------------------------------------------------------

def _process_detection(file_path, is_video=False):
    """
    Main detection pipeline that processes vehicles and license plates.
    Supports both images and videos and returns detection results.
    """
    debug_id = datetime.now().strftime("%Y%m%d%H%M%S")
    try:
        if is_video:
            return _process_video_detection(file_path, debug_id)
        else:
            return _process_image_detection(file_path, debug_id)
    except Exception as e:
        logger.error(f"Detection failed: {str(e)}")
        return [], None

def _process_video_detection(file_path, debug_id):
    """Helper to process video files for detection."""
    detections = []
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise ValueError("Invalid video file")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_filename = f"result_{debug_id}_processed.mp4"
    output_path = os.path.join(RESULTS_FOLDER, output_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_detections = _process_frame(frame, debug_id)
        for detection in frame_detections:
            out.write(detection['display_img'])
        detections.extend(frame_detections)
    cap.release()
    out.release()
    aggregated_detections = _aggregate_detections(detections)
    return aggregated_detections, output_path

def _process_image_detection(file_path, debug_id):
    img = cv2.imread(file_path)
    if img is None:
        raise ValueError("Invalid image file")
    logger.info(f"Processing image: {file_path}, dimensions: {img.shape}")
    detections = _process_frame(img, debug_id)
    if not detections:
        detections = [_default_detection(img)]
    detection_types = [d['violation_type'] for d in detections]
    detection_status = [d['detected'] for d in detections]
    logger.info(f"Image detection results: types={detection_types}, detected={detection_status}")
    return detections, None


def _process_frame(frame, debug_id):
    """
    Process a single frame for vehicle and license plate detection.
    Returns only the highest confidence detection with a single bounding box.
    """
    detections = []
    
    try:
        frame, display_img = _resize_and_copy_frame(frame)
        detected_violations = _init_detected_violations()
        
        logger.info(f"Processing frame with dimensions: {frame.shape}")
        
        # Collect all detections without drawing
        _detect_overloaded_vehicles(frame, detected_violations, debug_id, detections)
        _detect_overcrowded_vehicles(frame, detected_violations, debug_id, detections)
        
        logger.info(f"Raw detections before filtering: {[(d['violation_type'], d['confidence'], d['detected']) for d in detections]}")
        
        # Filter detections with confidence > 0.5
        valid_detections = [d for d in detections if d['confidence'] > 0.5]
        
        if not valid_detections:
            return [_default_detection(display_img)]
        
        # Select the highest confidence detection
        best_detection = max(valid_detections, key=lambda d: d['confidence'])
        
        # Draw only the best detection
        final_detection = _draw_best_detection(best_detection, display_img)
        
        logger.info(f"Selected best detection: {best_detection['violation_type']} with confidence {best_detection['confidence']}")
        
        return [final_detection]
        
    except Exception as e:
        logger.error(f"Frame processing failed: {str(e)}")
        import traceback
        logger.error(f"Frame processing failed: {e}\n{traceback.format_exc()}")
        return [_default_detection(display_img)]



def _resize_and_copy_frame(frame):
    height, width = frame.shape[:2]
    if width > 640:
        scale_factor = 640 / width
        frame = cv2.resize(frame, (640, int(height * scale_factor)))
    display_img = frame.copy()
    return frame, display_img

def _init_detected_violations():
    return {
        'overloaded': False,
        'overcrowded': False,
    }

def _default_detection(display_img):
    return {
        'detected': False,
        'display_img': display_img,
        'plate_text': "UNKNOWN",
        'confidence': 0.0,
        'violation_type': 'none'
    }

def _detect_overloaded_vehicles(frame, detected_violations, debug_id, detections):
    overload_results = overload_model(frame, conf=0.2)
    logger.info(f"Overload detection results: {len(overload_results)} with {sum(len(r.boxes) for r in overload_results)} boxes")
    
    for result in overload_results:
        for box in result.boxes:
            _handle_overload_box(box, frame, detected_violations, debug_id, detections)

def _handle_overload_box(box, frame, detected_violations, debug_id, detections):
    cls_id = int(box.cls.item())
    conf = float(box.conf.item())
    
    if conf > 0.5 and cls_id == 1:
        detected_violations['overloading'] = True
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        if (x1 >= x2) or (y1 >= y2) or (x2 > frame.shape[1]) or (y2 > frame.shape[0]):
            return
        
        vehicle_img = frame[y1:y2, x1:x2]
        if vehicle_img.size > 0 and vehicle_img.shape[0] > 20 and vehicle_img.shape[1] > 20:
            plate_results = plate_model(vehicle_img, conf=0.2)
            
            # Store detection data without drawing immediately
            detection_data = {
                'detected': True,
                'plate_text': "UNKNOWN",
                'confidence': conf,
                'violation_type': 'overloaded',
                'bbox': (x1, y1, x2, y2),
                'vehicle_img': vehicle_img,
                'plate_results': plate_results,
                'offset': (x1, y1)
            }
            
            # Process plate if found
            if plate_results and any(p.boxes for p in plate_results):
                plate_text = _process_plate_for_detection(plate_results, vehicle_img, debug_id, 'overloaded')
                detection_data['plate_text'] = plate_text
            
            detections.append(detection_data)

def _detect_overcrowded_vehicles(frame, detected_violations, debug_id, detections):
    overcrowded_results = overcrowded_model(frame, conf=0.2)
    logger.info(f"Overcrowded detection results: {len(overcrowded_results)} with {sum(len(r.boxes) for r in overcrowded_results)} boxes")
    
    for result in overcrowded_results:
        for box in result.boxes:
            _handle_overcrowded_box(box, frame, detected_violations, debug_id, detections)

def _handle_overcrowded_box(box, frame, detected_violations, debug_id, detections):
    cls_id = int(box.cls.item())
    conf = float(box.conf.item())
    
    if conf > 0.5 and cls_id == 0:
        detected_violations['Overcrowded'] = True
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        if (x1 >= x2) or (y1 >= y2) or (x2 > frame.shape[1]) or (y2 > frame.shape[0]):
            return
        
        bike_img = frame[y1:y2, x1:x2]
        if bike_img.size > 0 and bike_img.shape[0] > 20 and bike_img.shape[1] > 20:
            plate_results = plate_model(bike_img, conf=0.2)
            
            # Store detection data without drawing immediately
            detection_data = {
                'detected': True,
                'plate_text': "UNKNOWN",
                'confidence': conf,
                'violation_type': 'overcrowded',
                'bbox': (x1, y1, x2, y2),
                'vehicle_img': bike_img,
                'plate_results': plate_results,
                'offset': (x1, y1)
            }
            
            # Process plate if found
            if plate_results and any(p.boxes for p in plate_results):
                plate_text = _process_plate_for_detection(plate_results, bike_img, debug_id, 'overcrowded')
                detection_data['plate_text'] = plate_text
            
            detections.append(detection_data)



def _process_plate_for_detection(plate_results, vehicle_img, debug_id, violation_type):
    """Process plate results and return plate text without drawing."""
    for plate in plate_results:
        best_plate = _find_best_plate_box(plate)
        if best_plate:
            px1, py1, px2, py2 = _get_valid_plate_coords(best_plate, vehicle_img)
            if px1 is None:
                continue
            
            plate_img = vehicle_img[py1:py2, px1:px2]
            if _is_plate_img_valid(plate_img):
                combined_debug_id = f"{debug_id}_{violation_type}"
                plate_text = _perform_ocr(plate_img, combined_debug_id)
                return _validate_plate(plate_text)
    
    return "UNKNOWN"


def _draw_best_detection(detection_data, display_img):
    """Draw the bounding box and annotations for the best detection."""
    x1, y1, x2, y2 = detection_data['bbox']
    violation_type = detection_data['violation_type']
    confidence = detection_data['confidence']
    plate_text = detection_data['plate_text']
    
    # Choose color based on violation type
    color = (0, 255, 0) if violation_type == 'overloaded' else (255, 0, 0)
    
    # Draw main bounding box
    cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
    
    # Draw violation type label
    cv2.putText(display_img, f"{violation_type.title()}: {confidence:.2f}",
                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Process and draw plate if available
    if detection_data['plate_results'] and any(p.boxes for p in detection_data['plate_results']):
        _draw_plate_for_best_detection(detection_data, display_img)
    
    # Draw plate text
    cv2.putText(display_img, f"Plate: {plate_text}",
                (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return {
        'detected': True,
        'display_img': display_img,
        'plate_text': plate_text,
        'confidence': confidence,
        'violation_type': violation_type
    }

def _draw_plate_for_best_detection(detection_data, display_img):
    """Draw plate bounding box for the best detection."""
    vehicle_img = detection_data['vehicle_img']
    plate_results = detection_data['plate_results']
    x1_offset, y1_offset = detection_data['offset']
    
    for plate in plate_results:
        best_plate = _find_best_plate_box(plate)
        if best_plate:
            px1, py1, px2, py2 = _get_valid_plate_coords(best_plate, vehicle_img)
            if px1 is None:
                continue
            
            # Draw plate rectangle on vehicle
            cv2.rectangle(vehicle_img, (px1, py1), (px2, py2), (0, 0, 255), 2)
            
            # Draw plate rectangle on display image
            cv2.rectangle(display_img,
                         (x1_offset+px1, y1_offset+py1),
                         (x1_offset+px2, y1_offset+py2),
                         (0, 0, 255), 2)
            break  # Only draw the first valid plate






def _find_best_plate_box(plate):
    """Find the plate box with the highest confidence."""
    if not hasattr(plate, 'boxes') or not plate.boxes:
        return None
    best_conf = 0
    best_plate = None
    for plate_box in plate.boxes:
        plate_conf = float(plate_box.conf.item())
        if plate_conf > best_conf:
            best_conf = plate_conf
            best_plate = plate_box
    return best_plate

def _get_valid_plate_coords(plate_box, vehicle_img):
    """Get valid coordinates for the plate box, ensuring they are within image bounds."""
    px1, py1, px2, py2 = map(int, plate_box.xyxy[0].tolist())
    px1 = max(px1, 0)
    py1 = max(py1, 0)
    px2 = min(px2, vehicle_img.shape[1])
    py2 = min(py2, vehicle_img.shape[0])
    if px1 >= px2 or py1 >= py2:
        return (None, None, None, None)
    return (px1, py1, px2, py2)

def _draw_plate_rectangle(img, px1, py1, px2, py2):
    """Draw a rectangle around the plate on the image."""
    cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)

def _is_plate_img_valid(plate_img):
    """Check if the plate image is large enough for OCR."""
    return plate_img.size > 0 and plate_img.shape[0] > 15 and plate_img.shape[1] > 30

def _extract_plate_text(plate_img, debug_id, violation_type):
    """Perform OCR and validate the plate text."""
    raw_text = _perform_ocr(plate_img, debug_id + f"_{violation_type}")
    return _validate_plate(raw_text)

def _draw_plate_on_display(display_img, x1_offset, y1_offset, px1, py1, px2, py2, plate_text,violation_type, conf):
    """Draw rectangle and plate text on the display image."""
    cv2.rectangle(display_img, 
                  (x1_offset+px1, y1_offset+py1), 
                  (x1_offset+px2, y1_offset+py2), 
                  (0, 0, 255), 2)
    cv2.putText(display_img, f"Plate: {plate_text}", 
                (x1_offset, y1_offset+py2+20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    logger.info(f"Appending detection result | Type: {violation_type}, Conf: {conf}, Plate: {plate_text}")

def _append_detection_result(detections, display_img, plate_text, conf, violation_type):
    """Append the detection result to the detections list."""
    detected_flag = conf > 0.5
    logger.info(f"Setting detection result: detected={detected_flag}, confidence={conf}")

    detection_result = {
        'detected': detected_flag,  # Set detected based on confidence threshold
        'display_img': display_img.copy(),
        'plate_text': plate_text,
        'confidence': conf,
        'violation_type': violation_type
    }
    detections.append(detection_result)

def _aggregate_detections(detections):
    """
    Aggregate detections from multiple frames or multiple detection types.
    Prioritizes valid violation detections over 'none'.
    """
    if not detections:
        logger.warning("No detections provided to aggregate_detections")
        return [_default_detection(None)]

    # Group detections by violation type and keep the highest confidence
    detection_by_type = {}
    for detection in detections:
        v_type = detection['violation_type']
        logger.debug(f"Processing detection: type={v_type}, confidence={detection['confidence']}")
        if v_type != 'none' and (v_type not in detection_by_type or detection['confidence'] > detection_by_type[v_type]['confidence']):
            detection_by_type[v_type] = detection

    # If we have any valid violation detections, return them
    if detection_by_type:
        logger.info(f"Aggregated valid detections: {[(k, v['confidence']) for k, v in detection_by_type.items()]}")
        return list(detection_by_type.values())

    # Otherwise, return the first detection (likely a "none" detection)
    logger.info(f"No valid violations, returning first detection: {detections[0]['violation_type']}")
    return [detections[0]]

def _process_upload():
    """
    Process uploaded files, detect vehicles and license plates,
    and save results to the database.
    Refactored to reduce cognitive complexity.
    """
    if 'user_id' not in session:
        return redirect(url_for('login'))
    if 'file' not in request.files:
        return _error_response("No file uploaded")

    file = request.files['file']
    if not file or file.filename == '':
        return _error_response("No selected file")

    try:
        filename, upload_path = _save_uploaded_file(file)
        location = request.form.get('location', 'Unknown')
        is_video = _is_video_file(filename)
        detections, video_path = _process_detection(upload_path, is_video=is_video)
        if not detections:
            return _error_response("Failed to process image/video")

        user_id = session['user_id']
        user = User.query.get(user_id)
        user_role = user.role

        detection_results = []
        for idx, detection in enumerate(detections):
            result_filename, _ = _save_detection_result(
                detection, filename, video_path, is_video
            )
            _handle_detection_db_and_notifications(
                detection, user_id, user_role, location, result_filename, is_video
            )
            detection_results.append(
                _format_detection_result(
                    detection, result_filename, filename, is_video
                )
            )

        logger.info(f"Final detection_results for template: {[(d['violation_type'], d['confidence'], d['detected']) for d in detection_results]}")
        db.session.commit()
        notifications, unread_count = _get_notification_data(user_id)
        total_detections, recent_detections = _get_dashboard_stats(user, user_id)

        return render_template(
            'dashboard.html',
            total_detections=total_detections,
            recent_detections=recent_detections,
            detection_results=detection_results,
            multiple_detections=True,
            notifications=notifications,
            unread_count=unread_count,
            user_role=user_role
        )
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        return _error_response(f"Processing error: {str(e)}")


def _save_uploaded_file(file):
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)
    return filename, upload_path

def _is_video_file(filename):
    mime_type, _ = mimetypes.guess_type(filename)
    return mime_type and mime_type.startswith('video/')

def _save_detection_result(detection, filename, video_path, is_video):
    violation_type = detection['violation_type']
    if is_video:
        result_filename = os.path.basename(video_path)
        result_path = video_path
    else:
        result_img = detection['display_img']
        result_filename = f"result_{violation_type}_{filename}"
        result_path = os.path.join(RESULTS_FOLDER, result_filename)
        cv2.imwrite(result_path, result_img)
    return result_filename, result_path

def _handle_detection_db_and_notifications(detection, user_id, user_role, location, result_filename, is_video):
    violation_type = detection['violation_type']
    plate_text = detection['plate_text']
    confidence = detection['confidence']
    if detection['detected'] and confidence > 0.5:
        new_detection = DetectionLog(
            user_id=user_id,
            plate_number=plate_text,
            confidence= detection['confidence'] ,
            image_path=f'/static/results/{result_filename}' if not is_video else None,
            video_path=f'/static/results/{result_filename}' if is_video else None,
            status='pending',
            location=location,
            violation_type=violation_type,
            is_read=False
        )
        db.session.add(new_detection)
        db.session.flush()
        notification_message = f"New {violation_type} vehicle detected at {location} with plate number {plate_text}"
        create_notification(user_id, notification_message, new_detection.id)
        if user_role != 'admin':
            admins = User.query.filter_by(role='admin').all()
            username = User.query.get(user_id).username
            for admin in admins:
                if admin.id != user_id:
                    admin_notification = f"User {username} detected {violation_type} vehicle at {location} with plate number {plate_text}"
                    create_notification(admin.id, admin_notification, new_detection.id)

def _format_detection_result(detection, result_filename, filename, is_video):
    violation_type = detection.get('violation_type', 'none')
    plate_text = detection.get('plate_text', 'UNKNOWN')
    confidence = detection.get('confidence', 0.0)
    detected = detection.get('detected', False)

    return {
        'violation_type': violation_type.title() if violation_type != 'none' else 'No Violation',
        'plate_text': plate_text,
        'confidence': f"{confidence * 100:.2f}" if confidence > 0 else "0.00",
        'image_path': url_for('static', filename=f'results/{result_filename}') if not is_video else None,
        'video_path': url_for('static', filename=f'results/{result_filename}') if is_video else None,
        'download_url': url_for('download_result', filename=result_filename) if detected or not is_video else None,
        'txt_download_url': url_for('download_text', filename=f"{violation_type}_{filename.split('.')[0]}.txt") if detected else None,
        'detected': detected
    }



def _get_dashboard_stats(user, user_id):
    if user.role == 'user':
        total_detections = DetectionLog.query.filter_by(user_id=user_id).count()
        recent_detections = DetectionLog.query.filter_by(user_id=user_id)\
            .order_by(DetectionLog.timestamp.desc())\
            .limit(5)\
            .all()
    else:
        total_detections = DetectionLog.query.count()
        recent_detections = DetectionLog.query\
            .order_by(DetectionLog.timestamp.desc())\
            .limit(5)\
            .all()
    return total_detections, recent_detections


def _init_camera():
    """Initialize the camera and set is_camera_active."""
    global camera, is_camera_active
    with camera_lock:
        if camera is None:
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not camera.isOpened():
                camera = cv2.VideoCapture(1)
                if not camera.isOpened():
                    camera = cv2.VideoCapture("http://192.168.1.100:8080/video")
        is_camera_active = camera.isOpened()
    return is_camera_active

def _read_frame_from_camera():
    """Read a frame from the camera."""
    success, frame = camera.read()
    if not success:
        logger.error("Failed to read frame from camera")
        return None
    return frame

def _calculate_fps(prev_frame_time, frame_count):
    """Calculate FPS and return updated time and elapsed."""
    current_time = time.time()
    elapsed = current_time - prev_frame_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    return fps, current_time, elapsed

def _start_detection_thread(frame, debug_id, detection_result_ref, processing_frame_ref):
    """Start a thread to process a frame for detection."""
    def _process_frame_thread(frame, debug_id):
        try:
            detection_result_ref[0] = _process_frame(frame, debug_id)
        finally:
            processing_frame_ref[0] = False
    processing_frame_ref[0] = True
    thread = threading.Thread(
        target=_process_frame_thread,
        args=(frame.copy(), debug_id)
    )
    thread.daemon = True
    thread.start()

def _handle_detection_results(detections, display_frame, current_time, last_detection_time_ref, location):
    """Handle detection results and save to DB if needed."""
    violation_info = []
    for detection in detections:
        if not detection['detected']:
            continue
        violation_type = detection['violation_type']
        result_img = detection['display_img']
        plate_text = detection['plate_text']
        confidence = detection['confidence']
        violation_info.append({
            'type': violation_type,
            'plate': plate_text,
            'conf': confidence
        })
        display_frame = result_img
        if current_time - last_detection_time_ref[0] > 5 and confidence > 0.5:
            _save_detection_to_db(result_img, violation_type, plate_text, confidence, location)
            last_detection_time_ref[0] = current_time
    return violation_info, display_frame

def _save_detection_to_db(result_img, violation_type, plate_text, confidence, location):
    """Save detection result to the database and notify users."""
    try:
        result_filename = f"webcam_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
        result_path = os.path.join(RESULTS_FOLDER, result_filename)
        cv2.imwrite(result_path, result_img)
        if 'user_id' in session:
            user_id = session['user_id']
            user = User.query.get(user_id)
            with app.app_context():
                new_detection = DetectionLog(
                    user_id=user_id,
                    plate_number=plate_text,
                    confidence=confidence * 100,
                    image_path=f'/static/results/{result_filename}',
                    location=location,
                    violation_type=violation_type,
                    is_read=False
                )
                db.session.add(new_detection)
                db.session.flush()
                notification_message = f"New {violation_type} vehicle detected at {location} with plate number {plate_text}"
                create_notification(user_id, notification_message, new_detection.id)
                if user.role != 'admin':
                    admins = User.query.filter_by(role='admin').all()
                    for admin in admins:
                        if admin.id != user_id:
                            admin_notification = f"User {user.username} detected {violation_type} vehicle at {location} with plate number {plate_text}"
                            create_notification(admin.id, admin_notification, new_detection.id)
                db.session.commit()
                logger.info(f"Saved webcam detection: {violation_type}, plate={plate_text}, conf={confidence}")
    except Exception as e:
        logger.error(f"Failed to save detection: {str(e)}")
        if db.session.dirty:
            db.session.rollback()

def _draw_violation_overlay(frame, violation_info):
    """Draw overlays for detected violations on the frame."""
    if not violation_info:
        return frame
    y_pos = 30
    for info in violation_info:
        label = f"{info['type'].title()} Violation"
        plate = f"Plate: {info['plate']}"
        conf = f"Conf: {info['conf']:.2f}"
        color = (0, 255, 0) if info['type'] == 'overloaded' else (255, 0, 0)
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        frame_width = frame.shape[1]
        x_pos = frame_width - text_size[0] - 10
        cv2.putText(frame, label, (x_pos-1, y_pos-1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, label, (x_pos, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_pos += 25
        cv2.putText(frame, plate, (x_pos-1, y_pos-1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, plate, (x_pos, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_pos += 25
        cv2.putText(frame, conf, (x_pos-1, y_pos-1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, conf, (x_pos, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_pos += 40
    return frame

def _gen_frames():
    """
    Generate camera frames with object detection for overloaded vehicles.
    Used by the webcam feed to provide real-time detection.
    """
    global camera, is_camera_active

    if not _init_camera():
        logger.error("Failed to open camera")
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + open('static/camera_error.jpg', 'rb').read() + b'\r\n')
        return

    prev_frame_time = time.time()
    frame_count = 0
    detection_interval = 15
    location = "Live Camera"
    last_detection_time_ref = [0]
    detection_result_ref = [None]
    processing_frame_ref = [False]

    try:
        while is_camera_active:
            frame = _read_frame_from_camera()
            if frame is None:
                break
            frame_count += 1
            fps, prev_frame_time, frame_count = _update_fps(prev_frame_time, frame_count)
            display_frame = frame.copy()
            _draw_fps(display_frame, fps)
            _maybe_start_detection_thread(frame, frame_count, detection_interval, processing_frame_ref, detection_result_ref)
            display_frame = _process_detection_results_if_any(
                detection_result_ref, display_frame, last_detection_time_ref, location
            )
            buffer = _encode_frame(display_frame)
            if buffer is None:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer + b'\r\n')
    except Exception as e:
        logger.error(f"Camera error: {str(e)}")
    finally:
        _release_camera()

def _update_fps(prev_frame_time, frame_count):
    fps, current_time, elapsed = _calculate_fps(prev_frame_time, frame_count)
    if elapsed > 1.0:
        return fps, current_time, 0
    return fps, prev_frame_time, frame_count

def _draw_fps(display_frame, fps):
    cv2.putText(display_frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

def _maybe_start_detection_thread(frame, frame_count, detection_interval, processing_frame_ref, detection_result_ref):
    if frame_count % detection_interval == 0 and not processing_frame_ref[0]:
        try:
            debug_id = datetime.now().strftime("%Y%m%d%H%M%S")
            _start_detection_thread(frame, debug_id, detection_result_ref, processing_frame_ref)
        except Exception as e:
            logger.error(f"Failed to start processing thread: {str(e)}")
            processing_frame_ref[0] = False

def _process_detection_results_if_any(detection_result_ref, display_frame, last_detection_time_ref, location):
    if detection_result_ref[0]:
        detections = detection_result_ref[0]
        detection_result_ref[0] = None
        logger.info(f"Processing detection results in gen_frames: {detections}")
        violation_info, display_frame = _handle_detection_results(
            detections, display_frame, time.time(), last_detection_time_ref, location
        )
        display_frame = _draw_violation_overlay(display_frame, violation_info)
    return display_frame

def _encode_frame(display_frame):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
    ret, buffer = cv2.imencode('.jpg', display_frame, encode_param)
    if not ret:
        logger.error("Failed to encode frame")
        return None
    return buffer.tobytes()

def _release_camera():
    global camera, is_camera_active
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
        is_camera_active = False

#------------------------------------------------------------------------------
# Setup
#------------------------------------------------------------------------------

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(OCR_FOLDER, exist_ok=True)
os.makedirs(DEBUG_FOLDER, exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VehicleInspector")
file_handler = logging.FileHandler('app.log')
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)

# Set up the device for model inference
if torch.cuda.is_available():
    device_type = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device_type = "mps"
else:
    device_type = "cpu"
device = torch.device(device_type)
logger.info(f"Using device: {device}")

# Initialize camera variables
camera = None
camera_lock = Lock()
is_camera_active = False

# Model Loading
try:
    logger.info("Loading detection models...")
    overload_model = YOLO('best_overload.pt').to(device)  # For detecting overloaded vehicles
    overcrowded_model = YOLO('best_overcrowded.pt').to(device)  # For detecting overcrowded bikes
    plate_model = YOLO('best_plate.pt').to(device)  # License plate detection model
    reader = easyocr.Reader(['en'])
    logger.info("All models loaded successfully")
except Exception as e:
    logger.error(f"Model loading failed: {str(e)}")
    raise

#------------------------------------------------------------------------------
# Database Initialization and Application Start
#------------------------------------------------------------------------------

# Initialize database tables on application start
with app.app_context():
    db.create_all()
    logger.info("Database tables initialized")

# Start the application if run directly
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)