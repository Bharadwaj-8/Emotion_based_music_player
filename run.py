

import os
import sys
import argparse
import subprocess
from datetime import datetime

def print_banner():
    
    banner = """
  ═══════════════════════════════════════════════════╝
    """
    print(banner)

def check_dependencies():
    """Check if all dependencies are installed"""
    print("\n📦 Checking dependencies...")
    
    dependencies = {
        'tensorflow': False,
        'cv2': False,
        'flask': False,
        'spotipy': False,
        'numpy': False,
        'yaml': False
    }
    
    try:
        import tensorflow
        dependencies['tensorflow'] = True
        print(f"  ✅ TensorFlow {tensorflow.__version__}")
    except ImportError:
        print("  ❌ TensorFlow not found")
    
    try:
        import cv2
        dependencies['cv2'] = True
        print(f"  ✅ OpenCV {cv2.__version__}")
    except ImportError:
        print("  ❌ OpenCV not found")
    
    try:
        import flask
        dependencies['flask'] = True
        print(f"  ✅ Flask {flask.__version__}")
    except ImportError:
        print("  ❌ Flask not found")
    
    # try:
    #     import spotipy
    #     dependencies['spotipy'] = True
    #     print(f"  ✅ Spotipy {spotipy.__version__}")
    # except ImportError:
    #     print("  ❌ Spotipy not found")
    try:
        import spotipy
        dependencies['spotipy'] = True
    # Spotipy doesn't have __version__, so use try/except or importlib
        try:
            from importlib.metadata import version
            spotipy_version = version('spotipy')
            print(f"  ✅ Spotipy {spotipy_version}")
        except:
            try:
            # Alternative method for older Python
                import pkg_resources
                spotipy_version = pkg_resources.get_distribution('spotipy').version
                print(f"  ✅ Spotipy {spotipy_version}")
            except:
                print(f"  ✅ Spotipy (installed)")
    except ImportError:
        print("  ❌ Spotipy not found")
    try:
        import numpy
        dependencies['numpy'] = True
        print(f"  ✅ NumPy {numpy.__version__}")
    except ImportError:
        print("  ❌ NumPy not found")
    
    try:
        import yaml
        dependencies['yaml'] = True
        print(f"  ✅ PyYAML {yaml.__version__}")
    except ImportError:
        print("  ❌ PyYAML not found")
    
    all_installed = all(dependencies.values())
    
    if all_installed:
        print("\n✅ All dependencies found!")
    else:
        print("\n❌ Some dependencies are missing. Run: python run.py --setup")
    
    return all_installed

def train_model(args):
    """Train the emotion recognition model"""
    print("\n🎯 Training Model...")
    
    # Build command
    cmd = [sys.executable, '-m', 'src.training.train']
    
    if args.lightweight:
        cmd.append('--lightweight')
    
    if args.config:
        cmd.extend(['--config', args.config])
    
    # Run training
    subprocess.run(cmd)

def validate_model(args):
    """Run 30-day validation"""
    print("\n📊 Running 30-day Validation...")
    
    # Build command
    cmd = [sys.executable, '-m', 'src.training.validate_30day']
    
    if args.model:
        cmd.extend(['--model', args.model])
    
    if args.config:
        cmd.extend(['--config', args.config])
    
    if args.days:
        cmd.extend(['--days', str(args.days)])
    
    # Run validation
    subprocess.run(cmd)

def evaluate_model(args):
    """Evaluate trained model"""
    print("\n📈 Evaluating Model...")
    
    cmd = [sys.executable, '-m', 'src.training.evaluate']
    
    if args.model:
        cmd.extend(['--model', args.model])
    
    if args.config:
        cmd.extend(['--config', args.config])
    
    subprocess.run(cmd)

def run_webapp(args):
    """Run the web application"""
    print("\n🌐 Starting Web Application...")
    print("   Open your browser and go to: http://localhost:5000")
    print("   Press Ctrl+C to stop the server")
    print("-" * 50)
    
    from webapp.app import app
    app.run(debug=args.debug, host=args.host, port=args.port)

def run_realtime(args):
    """Run real-time emotion detection"""
    print("\n🎥 Starting Real-time Emotion Detection...")
    print("   Press 'q' to quit, 's' to save screenshot, 'r' to reset")
    print("-" * 50)
    
    cmd = [sys.executable, '-m', 'src.inference.real_time']
    
    if args.model:
        cmd.extend(['--model', args.model])
    
    if args.method:
        cmd.extend(['--method', args.method])
    
    if args.no_smoothing:
        cmd.append('--no-smoothing')
    
    subprocess.run(cmd)

def test_spotify(args):
    """Test Spotify connection and integration"""
    print("\n🎵 Testing Spotify Integration...")
    
    try:
        # Add the project root to Python path
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        
        from webapp.spotify_integration.spotify_client import SpotifyClient
        
        print("1️⃣  Initializing Spotify client...")
        client = SpotifyClient()
        
        print("2️⃣  Testing authentication...")
        if client.authenticate():
            user = client.get_user_info()
            print(f"   ✅ Authentication successful!")
            print(f"   👤 Connected as: {user['display_name']}")
            #print(f"   📧 Email: {user['email']}")
            
            print("\n3️⃣  Testing emotion-based search...")
            for emotion in ['happy', 'sad', 'angry']:
                tracks = client.search_songs_by_emotion(emotion, limit=3)
                print(f"   {emotion.capitalize()}: Found {len(tracks)} tracks")
            
            print("\n4️⃣  Testing recommendations...")
            recs = client.get_recommendations_by_emotion('happy', limit=5)
            print(f"   Got {len(recs)} recommendations for happy mood")
            
            print("\n5️⃣  Testing playlist creation...")
            test_tracks = client.search_songs_by_emotion('happy', limit=5)
            if test_tracks:
                playlist = client.create_emotion_playlist('test_happy', test_tracks)
                if playlist:
                    print(f"   ✅ Created test playlist: {playlist['name']}")
                    print(f"   🔗 URL: {playlist['external_urls']['spotify']}")
            
            print("\n✅ All Spotify tests passed!")
            return True
        else:
            print("❌ Spotify authentication failed")
            print("\n📝 Troubleshooting tips:")
            print("1. Check your credentials in config/spotify_config.yaml")
            print("2. Make sure you're connected to the internet")
            print("3. Verify your Spotify account is active")
            return False
            
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\nMake sure these files exist:")
        print("  - webapp/Spotify_integration/spotify_client.py")
        print("  - config/spotify_config.yaml")
        return False
    except Exception as e:
        print(f"❌ Error testing Spotify: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_emotion_player(args):
    """Run the full emotion-based music player with Spotify integration"""
    print("\n🎬 Starting Emotion-Based Music Player...")
    print("=" * 50)
    print("This will:")
    print("  1. Open your webcam")
    print("  2. Detect your emotion in real-time")
    print("  3. Play matching Spotify music")
    print("  4. Press 'q' to quit, 's' to manually switch playlist")
    print("=" * 50)
    
    try:
        # Create a simple launcher script
        launcher_script = f'''
import sys
import os
sys.path.insert(0, r"{os.path.dirname(os.path.abspath(__file__))}")

from webapp.emotion_player import EmotionMusicPlayer

player = EmotionMusicPlayer(model_path=r"{args.model}")
player.run_webcam_player()
'''
        
        # Save and run the launcher
        launcher_path = os.path.join(os.path.dirname(__file__), 'launch_player.py')
        with open(launcher_path, 'w') as f:
            f.write(launcher_script)
        
        subprocess.run([sys.executable, launcher_path])
        
        # Clean up
        if os.path.exists(launcher_path):
            os.remove(launcher_path)
            
    except Exception as e:
        print(f"❌ Error starting emotion player: {e}")
        print("\nMake sure you have:")
        print("1. Trained model at:", args.model)
        print("2. Spotify credentials configured")
        print("3. webapp/emotion_player.py file exists")

def setup_project(args):
    """Setup project structure and download requirements"""
    print("\n🔧 Setting up project...")
    
    # Create necessary directories
    directories = [
        'dataset/train/happy',
        'dataset/train/sad',
        'dataset/train/angry',
        'dataset/validation/happy',
        'dataset/validation/sad',
        'dataset/validation/angry',
        'models/trained',
        'models/trained/checkpoints',
        'logs',
        'validation_results',
        'webapp/static/css',
        'webapp/static/js',
        'webapp/static/images',
        'webapp/templates',
        'webapp/Spotify_integration',  # Fixed capitalization
        'config',
        'utils',
        'tests',
        'notebooks'
    ]
    
    print("\n📁 Creating directories...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✅ Created: {directory}")
    
    # Install requirements
    print("\n📦 Installing requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # Create Spotify config file
    config_path = 'config/spotify_config.yaml'
    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            f.write("""# Spotify API Configuration
# Get these from: https://developer.spotify.com/dashboard
spotify:
  client_id: "your_client_id_here"
  client_secret: "your_client_secret_here"
  redirect_uri: "http://localhost:8888/callback"
  scope: "playlist-modify-public playlist-modify-private user-read-playback-state user-modify-playback-state"
""")
        print(f"\n✅ Created {config_path} - add your Spotify credentials")
    
    print("\n" + "="*50)
    print("✅ SETUP COMPLETE!")
    print("="*50)
    print("\nNext steps:")
    print("1. Add your training images to dataset/train/[emotion]/")
    print("2. Add validation images to dataset/validation/[emotion]/")
    print("3. Add your Spotify credentials to config/spotify_config.yaml")
    print("4. Test Spotify: python run.py --test-spotify")
    print("5. Train model: python run.py --train")
    print("6. Validate: python run.py --validate")
    print("7. Run full player: python run.py --player")

def test_model(args):
    """Run model tests"""
    print("\n🧪 Running tests...")
    
    if args.test == 'all':
        cmd = [sys.executable, '-m', 'pytest', 'tests/', '-v']
    elif args.test == 'model':
        cmd = [sys.executable, '-m', 'pytest', 'tests/test_model.py', '-v']
    elif args.test == 'webcam':
        cmd = [sys.executable, '-m', 'pytest', 'tests/test_webcam.py', '-v']
    elif args.test == 'spotify':
        # Test Spotify directly
        test_spotify(args)
        return
    else:
        cmd = [sys.executable, '-m', 'pytest', f'tests/test_{args.test}.py', '-v']
    
    subprocess.run(cmd)

def main():
    parser = argparse.ArgumentParser(
        description='Emotion-Based Music Player',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --setup                 # Setup project structure
  python run.py --check                  # Check dependencies
  python run.py --train                  # Train the model
  python run.py --validate                # Run 30-day validation
  python run.py --webapp                  # Run web application
  python run.py --realtime                # Run real-time detection
  python run.py --player                  # Run full emotion player with Spotify
  python run.py --test-spotify            # Test Spotify connection
  python run.py --test model              # Run model tests
  python run.py --test spotify            # Test Spotify (alternative)
        """
    )
    
    # Main arguments
    parser.add_argument('--setup', action='store_true', help='Setup project structure')
    parser.add_argument('--check', action='store_true', help='Check dependencies')
    
    # Training arguments
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--lightweight', action='store_true', help='Use lightweight model')
    
    # Validation arguments
    parser.add_argument('--validate', action='store_true', help='Run 30-day validation')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate model')
    parser.add_argument('--days', type=int, default=30, help='Number of validation days')
    
    # Inference arguments
    parser.add_argument('--realtime', action='store_true', help='Run real-time detection')
    parser.add_argument('--webapp', action='store_true', help='Run web application')
    parser.add_argument('--player', action='store_true', help='Run full emotion player with Spotify')
    parser.add_argument('--method', type=str, default='haar', choices=['haar', 'dnn'],
                       help='Face detection method')
    parser.add_argument('--no-smoothing', action='store_true',
                       help='Disable temporal smoothing')
    
    # Spotify
    parser.add_argument('--test-spotify', action='store_true', help='Test Spotify connection')
    
    # Testing
    parser.add_argument('--test', type=str, choices=['all', 'model', 'webcam', 'spotify'],
                       help='Run tests')
    
    # Common arguments
    parser.add_argument('--model', type=str, default='models/trained/best_model.h5',
                       help='Path to trained model')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Config file path')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Web app host')
    parser.add_argument('--port', type=int, default=5000,
                       help='Web app port')
    parser.add_argument('--debug', action='store_true',
                       help='Run web app in debug mode')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # If no arguments, show help
    if len(sys.argv) == 1:
        parser.print_help()
        return
    
    # Check dependencies first (unless setting up or checking)
    if not args.setup and not args.check:
        if not check_dependencies():
            print("\n❌ Please install missing dependencies first:")
            print("   python run.py --setup")
            return
    
    # Execute requested command
    if args.check:
        check_dependencies()
    elif args.setup:
        setup_project(args)
    elif args.train:
        train_model(args)
    elif args.validate:
        validate_model(args)
    elif args.evaluate:
        evaluate_model(args)
    elif args.webapp:
        run_webapp(args)
    elif args.realtime:
        run_realtime(args)
    elif args.player:
        run_emotion_player(args)
    elif args.test_spotify:
        test_spotify(args)
    elif args.test:
        test_model(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)