import html
import json
import os
import re
import secrets
import shutil
import tempfile
import time
import traceback
from datetime import datetime, timezone
from functools import wraps
from urllib.parse import urlparse

from flask import Flask, Response, abort, jsonify, render_template, request, session
from werkzeug.utils import secure_filename

import accounts
import billing
import jobs
from jobs import UserFacingError
from agent_detector import agent_available, combine_results, run_agent
from detect_ai_video import analyze_video_characteristics, classify_score

try:
    import yt_dlp
except ImportError:  # pragma: no cover
    yt_dlp = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_EMAIL = os.environ.get('FEEDBACK_EMAIL', 'mokshoswal152@gmail.com')
FEEDBACK_LOG = os.path.join(BASE_DIR, 'feedback.log')

app = Flask(__name__, template_folder='templates')
if os.environ.get('TRUST_PROXY', '1') == '1':
    # Hosts like Render put one proxy in front of the app; trust its forwarded
    # client IP and https scheme (used for quotas and Stripe return URLs).
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm', 'flv', 'm4v'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB
YOUTUBE_HOSTS = {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com',
                 'youtu.be', 'www.youtu.be', 'youtube-nocookie.com', 'www.youtube-nocookie.com'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = os.environ.get('SESSION_COOKIE_SECURE', '0') == '1'
if not os.environ.get('SECRET_KEY'):
    print("[WARN] SECRET_KEY is not set; logins will reset when the server restarts.")


# ------------------------------------------------------------------ helpers
def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def is_youtube_url(url: str) -> bool:
    """Only YouTube links are accepted, so the server can't be pointed at arbitrary hosts."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme in ('http', 'https') and (parsed.hostname or '').lower() in YOUTUBE_HOSTS


def current_user():
    uid = session.get('user_id')
    user = accounts.get_user(uid) if uid else None
    if uid and not user:
        session.pop('user_id', None)
    return user


def client_ip() -> str:
    return request.remote_addr or 'unknown'


def quota_subject(user) -> str:
    return f"user:{user['id']}" if user else f"ip:{client_ip()}"


def base_url() -> str:
    return (os.environ.get('PUBLIC_BASE_URL') or request.host_url).rstrip('/')


def account_payload(user):
    plan = accounts.effective_plan(user)
    limits = accounts.PLANS[plan]
    return {
        'logged_in': bool(user),
        'email': user['email'] if user else None,
        'plan': plan,
        'plan_name': limits['name'],
        'subscription_status': user.get('subscription_status') if user else None,
        'has_billing_account': bool(user and user.get('stripe_customer_id')),
        'usage': accounts.usage_for(quota_subject(user)),
        'limits': {'scans': limits['scans'], 'deep': limits['deep']},
        'agent_available': agent_available(),
        'billing_configured': billing.configured(),
        # Until Stripe is connected the site runs as a free beta (no pricing shown).
        'free_mode': not billing.configured(),
    }


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            return jsonify({'status': 'error', 'message': 'Please log in first.'}), 401
        return fn(user, *args, **kwargs)
    return wrapper


def reserve_quota(user, deep: bool):
    """Consume quota for one analysis. Returns (subject, kinds_used, error_response)."""
    plan = accounts.effective_plan(user)
    subject = quota_subject(user)
    if deep:
        if not agent_available():
            return subject, [], (jsonify({
                'status': 'error',
                'message': 'Deep AI scan is not configured on this server yet.',
            }), 503)
        if accounts.PLANS[plan]['deep'] == 0:
            return subject, [], (jsonify({
                'status': 'error', 'code': 'upgrade_required',
                'message': 'Deep AI scans need a free account. Sign up to get 3 per month.',
            }), 402)
    if not accounts.try_consume(subject, plan, 'scans'):
        msg = ('You have used all free guest scans this month. Create a free account for more.'
               if plan == 'anonymous' else
               'You have reached your monthly scan limit. Upgrade your plan for more.')
        return subject, [], (jsonify({'status': 'error', 'code': 'quota_exceeded', 'message': msg}), 402)
    used = ['scans']
    if deep:
        if not accounts.try_consume(subject, plan, 'deep'):
            accounts.refund(subject, 'scans')
            return subject, [], (jsonify({
                'status': 'error', 'code': 'quota_exceeded',
                'message': 'You have used all deep AI scans for this month. Upgrade for more.',
            }), 402)
        used.append('deep')
    return subject, used, None


def refund_all(subject, kinds):
    for kind in kinds:
        accounts.refund(subject, kind)


def build_response(heuristic: dict, filename: str, size_mb=None, method='metadata + frame-level heuristics',
                   agent: dict = None, agent_error: str = None, extra_factors=None, extra_auth=None,
                   score_override=None):
    factors = list(extra_factors or []) + list(heuristic.get('detection_factors', []))
    auth = list(extra_auth or []) + list(heuristic.get('authenticity_factors', []))
    score = heuristic['ai_score'] if score_override is None else score_override
    is_ai, confidence = classify_score(score, bool(auth))
    data = {
        'filename': filename,
        'size_mb': size_mb,
        'score': round(score, 4),
        'heuristic_score': heuristic['ai_score'],
        'is_ai': is_ai,
        'confidence': confidence,
        'factors': [f for f in factors if f != 'No AI markers detected'] or ['No AI markers detected'],
        'authenticity_factors': auth,
        'frame_details': heuristic.get('frame_details', {}),
        'analysis_method': method,
    }
    if agent:
        combined = combine_results({**heuristic, 'detection_factors': factors}, agent)
        data.update({
            'score': combined['score'],
            'is_ai': combined['is_ai'],
            'confidence': combined['confidence'],
            'analysis_method': f"Claude forensic agent ({agent.get('model')}) + {method}",
            'agent': {
                'verdict': agent['verdict'],
                'ai_probability': agent['ai_probability'],
                'summary': agent['summary'],
                'ai_evidence': agent['ai_evidence'],
                'authentic_evidence': agent['authentic_evidence'],
                'steps': agent['steps'],
            },
        })
    if agent_error:
        data['agent_error'] = agent_error
    return data


def maybe_run_agent(path, heuristic, context=None, on_step=None):
    try:
        return run_agent(path, heuristic=heuristic, context=context, on_step=on_step), None
    except Exception as e:
        print(f"[WARN] Agent analysis failed: {e}")
        traceback.print_exc()
        return None, 'The deep AI scan could not finish, so this result uses the quick scan only.'


# ------------------------------------------------------------------ pages
@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html', share=None, base_url=base_url())


@app.route('/r/<scan_id>')
def shared_result(scan_id):
    """Shareable result page: same app, opened on a saved result."""
    scan = accounts.get_scan(scan_id)
    if not scan:
        abort(404)
    data = scan['data']
    verdict = 'Likely AI-generated' if data.get('is_ai') else 'Likely authentic'
    share = {'id': scan_id, 'title': f"{verdict}: {data.get('filename') or 'video'}",
             'description': f"AI score {round(float(data.get('score') or 0) * 100)}% "
                            f"({data.get('confidence', 'Low')} confidence) — checked with AI Video Detector."}
    return render_template('index.html', share=share, base_url=base_url())


@app.route('/privacy')
def privacy():
    return render_template('privacy.html', base_url=base_url())


@app.route('/robots.txt')
def robots():
    return Response(f"User-agent: *\nAllow: /\nDisallow: /api/\nDisallow: /r/\nSitemap: {base_url()}/sitemap.xml\n",
                    mimetype='text/plain')


@app.route('/sitemap.xml')
def sitemap():
    urls = ''.join(f"<url><loc>{base_url()}{p}</loc></url>" for p in ('/', '/privacy'))
    return Response('<?xml version="1.0" encoding="UTF-8"?>'
                    f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
                    mimetype='application/xml')


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'service': 'AI Video Detector'}), 200


@app.errorhandler(413)
def too_large(_e):
    return jsonify({'status': 'error', 'message': 'File is too large (max 500 MB).'}), 413


# ------------------------------------------------------------------ auth
@app.route('/api/auth/signup', methods=['POST'])
def signup():
    data = request.get_json(silent=True) or {}
    try:
        user = accounts.create_user(data.get('email', ''), data.get('password', ''))
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    session.clear()
    session['user_id'] = user['id']
    session.permanent = True
    return jsonify({'status': 'success', 'account': account_payload(user)})


@app.route('/api/auth/login', methods=['POST'])
def login():
    data = request.get_json(silent=True) or {}
    user = accounts.authenticate(data.get('email', ''), data.get('password', ''))
    if not user:
        return jsonify({'status': 'error', 'message': 'Wrong email or password.'}), 401
    session.clear()
    session['user_id'] = user['id']
    session.permanent = True
    return jsonify({'status': 'success', 'account': account_payload(user)})


@app.route('/api/auth/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'status': 'success'})


@app.route('/api/me')
def me():
    return jsonify({'status': 'success', 'account': account_payload(current_user())})


# ------------------------------------------------------------------ analysis
@app.route('/api/analyze', methods=['POST'])
def analyze_video():
    """Handle video upload and analysis"""
    if 'video' not in request.files:
        return jsonify({'status': 'error', 'message': 'No video file provided'}), 400

    file = request.files['video']
    if not file.filename:
        return jsonify({'status': 'error', 'message': 'No video selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({
            'status': 'error',
            'message': f'Invalid file type. Allowed: {", ".join(sorted(ALLOWED_EXTENSIONS))}'
        }), 400

    deep = str(request.form.get('deep', '')).lower() in ('1', 'true', 'yes')
    user = current_user()
    subject, used, err = reserve_quota(user, deep)
    if err:
        return err

    original_name = os.path.basename(file.filename)
    safe_name = secure_filename(original_name) or 'video'
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{int(time.time())}_{secrets.token_hex(4)}_{safe_name}")
    try:
        file.save(filepath)
    except Exception:
        refund_all(subject, used)
        _remove(filepath)
        raise
    user_id = user['id'] if user else None

    def work(job):
        try:
            job.step('Reading metadata and Content Credentials')
            heuristic = analyze_video_characteristics(filepath, original_filename=original_name)
            job.step('Quick scan finished')
            agent, agent_error = (None, None)
            if deep:
                job.step('Starting the deep AI investigation')
                agent, agent_error = maybe_run_agent(filepath, heuristic, on_step=job.step)
                if agent is None:
                    accounts.refund(subject, 'deep')
            data = build_response(heuristic, original_name, size_mb=heuristic['size_mb'],
                                  agent=agent, agent_error=agent_error)
            return {'data': data, 'scan_id': accounts.save_scan(user_id, data, 'upload')}
        finally:
            _remove(filepath)  # never keep user uploads on disk

    job_id = jobs.submit(work, on_error=lambda: refund_all(subject, used))
    return jsonify({'status': 'queued', 'job_id': job_id, 'account': account_payload(user)}), 202


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


@app.route('/api/jobs/<job_id>')
def job_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({'status': 'error', 'message': 'This scan has expired. Please run it again.'}), 404
    return jsonify({'status': 'success', 'job': job})


@app.route('/api/scans')
@login_required
def my_scans(user):
    return jsonify({'status': 'success', 'scans': accounts.list_scans(user['id'])})


@app.route('/api/scans/<scan_id>', methods=['GET'])
def get_scan(scan_id):
    scan = accounts.get_scan(scan_id)
    if not scan:
        return jsonify({'status': 'error', 'message': 'Result not found.'}), 404
    return jsonify({'status': 'success', 'scan': scan})


@app.route('/api/scans/<scan_id>', methods=['DELETE'])
@login_required
def delete_scan(user, scan_id):
    if not accounts.delete_scan(user['id'], scan_id):
        return jsonify({'status': 'error', 'message': 'Result not found.'}), 404
    return jsonify({'status': 'success'})


STRONG_PATTERNS = [
    r'\bai[\s\-]?generated\b', r'\bgenerated\s+by\s+ai\b', r'\bai[\s\-]?made\b', r'\bmade\s+by\s+ai\b',
    r'\bcreated\s+(by|with)\s+ai\b', r'\bdeepfake\b', r'\bsynthetic\s+(media|video)\b',
    r'\bmade\s+with\s+(sora|runway|pika|kling|luma|midjourney|veo|imagen)\b',
    r'#ai(generated|video|art|made)\b', r'#deepfake\b', r'#sora\b', r'#runway\b', r'#midjourney\b', r'#veo3?\b',
]
TOOL_NAMES = r'\b(sora|runway|pika|kling|luma\s+dream|midjourney|stable\s+video|veo\s?\d?|hailuo|hunyuan|wan\s?2\.\d)\b'
CONTEXTUAL_PATTERNS = [
    r'\bai\s+(recreates?|imagines?|reimagines?|reconstructs?|reenacts?|sings?|performs?|narrates?|generates?|creates?|made|makes?|drew|paints?|animates?)\b',
    r'\bai\s+version\s+of\b',
    r'\bai[\s\-]+(animation|render|footage|clip|short|movie|film)\b',
    r'\bgenerated\s+(with|using|by|via)\s+(ai|artificial)\b',
    r'\bi\s+asked\s+ai\b', r'\bwhat\s+(if\s+)?ai\s+(thinks|made|created|imagined|generated)\b',
]
AI_TAGS = {'deepfake', 'ai video', 'ai-generated', 'ai generated', 'synthetic media', 'sora', 'sora ai',
           'ai animation', 'runway ml', 'pika labs', 'kling ai', 'midjourney video', 'stable video diffusion',
           'veo 3', 'veo3', 'ai short film', 'ai movie'}
# Tags that mean the video is *about* AI rather than made by it.
DISCUSSION_MARKERS = r'\b(review|tutorial|explained|news|how\s+to|vs\.?|comparison|reaction|podcast|interview)\b'


def score_youtube_metadata(info: dict):
    """Score title/description/tags. Returns (score, factors, authenticity_factors)."""
    title = info.get('title') or ''
    description = (info.get('description') or '').lower()
    tags = [str(t).lower() for t in (info.get('tags') or [])]
    haystack = ' '.join([title.lower(), description, (info.get('uploader') or '').lower(),
                         (info.get('channel') or '').lower(), ' '.join(tags)])
    score, factors, auth = 0.0, [], []

    strong = {m.group(0) for p in STRONG_PATTERNS for m in [re.search(p, haystack)] if m}
    tools = {m.group(0) for m in re.finditer(TOOL_NAMES, haystack)}
    contextual = {m.group(0).strip() for p in CONTEXTUAL_PATTERNS for m in [re.search(p, haystack)] if m}
    discussion = re.search(DISCUSSION_MARKERS, title.lower())

    if strong:
        score += 0.45
        factors.append(f"Creator labels it as AI: {', '.join(sorted(strong))}")
    if tools:
        score += 0.15
        factors.append(f"Mentions AI video tools: {', '.join(sorted(tools))}")
    if contextual:
        score += 0.15
        factors.append(f"AI generation phrasing: {', '.join(sorted(contextual))}")
    matching_tags = sorted(t for t in tags if t in AI_TAGS)
    if matching_tags:
        score += 0.15
        factors.append(f"AI-specific tags: {', '.join(matching_tags)}")
    if discussion and (strong or tools or contextual):
        score -= 0.15
        auth.append(f"Title suggests the video discusses AI ('{discussion.group(0)}') rather than being AI-made")

    categories = [str(c).lower() for c in (info.get('categories') or [])]
    if any(c in {'news & politics', 'sports', 'travel & events', 'pets & animals'} for c in categories):
        auth.append(f"Real-world content category: {', '.join(categories)}")
    if info.get('was_live') or info.get('is_live'):
        auth.append("Originally a live broadcast")
        score -= 0.3
    duration = info.get('duration') or 0
    if duration > 900 and not strong:
        auth.append(f"Long-form content ({int(duration / 60)} min)")
        score -= 0.1
    return max(0.0, min(score, 0.7)), factors, auth


def _yt_opts(**extra):
    opts = {
        'quiet': True, 'no_warnings': True, 'noplaylist': True,
        'socket_timeout': 30, 'geo_bypass': True,
    }
    opts.update(extra)
    return opts


def download_for_analysis(url: str, tmpdir: str):
    opts = _yt_opts(
        format=('best[height<=720][ext=mp4][vcodec!=none]/best[height<=720][vcodec!=none]/'
                'bestvideo[height<=720]/best'),
        outtmpl=os.path.join(tmpdir, 'video.%(ext)s'),
        max_filesize=150 * 1024 * 1024,
        download_ranges=yt_dlp.utils.download_range_func(None, [(0, 180)]),
    )
    with yt_dlp.YoutubeDL(opts) as dl:
        dl.download([url])
    for fname in os.listdir(tmpdir):
        if fname.startswith('video.') and not fname.endswith('.part'):
            return os.path.join(tmpdir, fname)
    return None


@app.route('/api/analyze-url', methods=['POST'])
def analyze_url():
    """Analyze a YouTube video: creator metadata + downloaded frames (+ optional agent)."""
    data = request.get_json(silent=True) or {}
    url = str(data.get('url') or '').strip()
    deep = bool(data.get('deep'))
    if not url:
        return jsonify({'status': 'error', 'message': 'No URL provided'}), 400
    if not is_youtube_url(url):
        return jsonify({'status': 'error', 'message': 'Please paste a valid YouTube link.'}), 400
    if yt_dlp is None:
        return jsonify({'status': 'error', 'message': 'YouTube support is not installed on this server.'}), 503

    user = current_user()
    subject, used, err = reserve_quota(user, deep)
    if err:
        return err

    user_id = user['id'] if user else None
    job_id = jobs.submit(lambda job: _analyze_url_job(job, url, deep, subject, user_id),
                         on_error=lambda: refund_all(subject, used))
    return jsonify({'status': 'queued', 'job_id': job_id, 'account': account_payload(user)}), 202


def _fetch_info(url):
    try:
        with yt_dlp.YoutubeDL(_yt_opts(skip_download=True)) as ydl:
            return ydl.extract_info(url, download=False)
    except Exception as e:
        msg = str(e).lower()
        if 'private' in msg:
            text = 'This video is private and cannot be analyzed.'
        elif ('age' in msg and 'restrict' in msg) or 'confirm your age' in msg:
            text = 'This video is age-restricted and cannot be analyzed.'
        elif 'not a bot' in msg or 'sign in to confirm' in msg:
            text = ('YouTube is blocking requests from this server right now. '
                    'Download the video and upload the file instead.')
        elif 'unavailable' in msg or 'not available' in msg:
            text = 'This video is unavailable or restricted in this region. Please try a different video.'
        else:
            text = 'Could not fetch this video. Make sure the URL is a valid YouTube link.'
        raise UserFacingError(text) from e


def _analyze_url_job(job, url, deep, subject, user_id):
    job.step('Fetching video details from YouTube')
    info = _fetch_info(url)
    title = info.get('title') or 'Unknown Title'
    meta_score, meta_factors, meta_auth = score_youtube_metadata(info)
    tmpdir = tempfile.mkdtemp(prefix='ytvid_')
    try:
        path = None
        if (info.get('duration') or 0) <= 3600 and not info.get('is_live'):
            job.step('Downloading the video (first 3 minutes)')
            try:
                path = download_for_analysis(url, tmpdir)
            except Exception as de:
                print(f"[WARN] Download for frame analysis failed: {de}")
                job.step('Download blocked — using title, description and tags only')

        if path:
            job.step('Analyzing frames')
            heuristic = analyze_video_characteristics(path, original_filename=title, run_frames=True)
            # The downloaded file's own metadata is YouTube's re-encode, so ignore the filename/
            # "no audio" signals there and rely on frames + creator metadata.
            visual = [f for f in heuristic['detection_factors'] if f.startswith('Visual:')]
            frame_score = float(heuristic.get('frame_score', 0.0))
            heuristic['detection_factors'] = visual
            heuristic['authenticity_factors'] = [f for f in heuristic['authenticity_factors'] if f.startswith('Visual:')]
            combined_score = min(meta_score + frame_score, 1.0)
            method = 'YouTube creator metadata + frame-level heuristics'
        else:
            heuristic = {'ai_score': meta_score, 'detection_factors': [], 'authenticity_factors': [],
                         'frame_details': {}}
            combined_score = meta_score
            method = 'YouTube creator metadata only (video could not be downloaded)'

        agent, agent_error = (None, None)
        if deep:
            if path:
                job.step('Starting the deep AI investigation')
                context = f"YouTube title: {title}\nChannel: {info.get('channel') or info.get('uploader')}\n" \
                          f"Description: {(info.get('description') or '')[:1500]}\nTags: {', '.join(info.get('tags') or [])[:500]}"
                agent, agent_error = maybe_run_agent(path, heuristic, context=context, on_step=job.step)
            else:
                agent_error = 'The video could not be downloaded, so the deep AI scan was skipped.'
            if agent is None:
                accounts.refund(subject, 'deep')

        result = build_response(heuristic, title, method=method, agent=agent, agent_error=agent_error,
                                extra_factors=meta_factors, extra_auth=meta_auth, score_override=combined_score)
        return {'data': result, 'scan_id': accounts.save_scan(user_id, result, 'youtube')}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------ billing
@app.route('/api/create-checkout', methods=['POST'])
def create_checkout():
    data = request.get_json(silent=True) or {}
    plan = data.get('plan')
    if plan not in accounts.PAID_PLANS:
        return jsonify({'status': 'error', 'message': 'Unknown plan.'}), 400
    user = current_user()
    if not user:
        return jsonify({'status': 'error', 'code': 'login_required',
                        'message': 'Create a free account or log in to subscribe.'}), 401
    if not billing.configured():
        return jsonify({'status': 'not_configured',
                        'message': 'Payments are not set up on this server yet.'}), 503
    if accounts.effective_plan(user) == plan:
        return jsonify({'status': 'error', 'message': 'You are already on this plan.'}), 400
    try:
        if accounts.effective_plan(user) in accounts.PAID_PLANS and user.get('stripe_customer_id'):
            # Plan changes go through the customer portal so Stripe handles proration.
            url = billing.create_portal_session(user, base_url())
        else:
            url = billing.create_checkout_session(user, plan, base_url())
        return jsonify({'status': 'success', 'url': url})
    except Exception as e:
        print(f"[ERROR] Checkout failed: {e}")
        return jsonify({'status': 'error', 'message': 'Could not start checkout. Please try again.'}), 502


@app.route('/api/billing-portal', methods=['POST'])
@login_required
def billing_portal(user):
    if not billing.configured():
        return jsonify({'status': 'not_configured', 'message': 'Payments are not set up yet.'}), 503
    try:
        return jsonify({'status': 'success', 'url': billing.create_portal_session(user, base_url())})
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        print(f"[ERROR] Portal failed: {e}")
        return jsonify({'status': 'error', 'message': 'Could not open billing right now.'}), 502


@app.route('/api/stripe/webhook', methods=['POST'])
def stripe_webhook():
    try:
        result = billing.handle_webhook(request.get_data(), request.headers.get('Stripe-Signature', ''))
    except RuntimeError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 503
    except Exception as e:
        print(f"[WARN] Rejected webhook: {e}")
        return jsonify({'status': 'error', 'message': 'Invalid webhook'}), 400
    return jsonify({'status': 'ok', 'result': result})


@app.route('/api/plans')
def plans():
    return jsonify({'status': 'success', 'plans': accounts.PLANS})


# ------------------------------------------------------------------ benchmark
@app.route('/api/benchmark', methods=['GET'])
def benchmark_report():
    """Return a cached benchmark report, if one has been generated."""
    report_path = os.path.join(BASE_DIR, 'benchmark_report.json')
    if not os.path.isfile(report_path):
        return jsonify({
            'status': 'not_measured',
            'message': ('No labeled benchmark has been run yet. Run '
                        '`python benchmark.py benchmark_manifest.jsonl --output benchmark_report.json`.'),
            'required_fields': ['path', 'label', 'source', 'notes'],
        }), 200
    try:
        with open(report_path, encoding='utf-8') as fh:
            report = json.load(fh)
        report.pop('items', None)  # don't publish per-file details
        return jsonify({'status': 'measured', 'report': report}), 200
    except Exception as e:
        print(f"[ERROR] Benchmark read failed: {e}")
        return jsonify({'status': 'error', 'message': 'Benchmark report is unreadable.'}), 500


# ------------------------------------------------------------------ feedback
@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Receive user feedback and email it to the owner."""
    data = request.get_json(silent=True) or {}
    name = str(data.get('name') or 'Anonymous')[:100]
    email = str(data.get('email') or 'Not provided')[:120]
    rating = str(data.get('rating') or 'Not rated')[:10]
    message = str(data.get('message', '')).strip()[:5000]
    if not message:
        return jsonify({'status': 'error', 'message': 'Message is required'}), 400

    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    try:
        with open(FEEDBACK_LOG, 'a', encoding='utf-8') as f:
            f.write(f"\n--- {timestamp} ---\nName: {name}\nEmail: {email}\nRating: {rating}\nMessage: {message}\n")
    except Exception as log_err:
        print(f"[WARN] Could not write feedback log: {log_err}")

    api_key = os.environ.get('RESEND_API_KEY', '')
    if api_key:
        try:
            import resend
            resend.api_key = api_key
            stars = '★' * int(rating) if rating.isdigit() and 0 < int(rating) <= 5 else html.escape(rating)
            esc = html.escape
            rows = [('Name', esc(name)), ('Email', esc(email)), ('Rating', stars),
                    ('Message', esc(message).replace('\n', '<br>')), ('Time', timestamp)]
            body = ''.join(
                f'<tr><td style="padding:10px;border:1px solid #ddd;font-weight:bold;width:120px;">{k}</td>'
                f'<td style="padding:10px;border:1px solid #ddd;">{v}</td></tr>' for k, v in rows)
            resend.Emails.send({
                "from": "AI Video Detector <onboarding@resend.dev>",
                "to": [FEEDBACK_EMAIL],
                "subject": f"New Feedback ({rating}) — AI Video Detector",
                "html": f'<html><body style="font-family:sans-serif;color:#222;"><h2>New Feedback</h2>'
                        f'<table style="border-collapse:collapse;max-width:600px;">{body}</table></body></html>',
            })
        except Exception as mail_err:
            print(f"[WARN] Email sending failed: {mail_err}")
    return jsonify({'status': 'success', 'message': 'Feedback received'}), 200


if __name__ == '__main__':
    print("AI Video Detector running on http://localhost:5000")
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1', host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
