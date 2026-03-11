# test_spotify_integration.py
from webapp.spotify_integration.spotify_client import SpotifyClient
from webapp.spotify_integration.playlist_mapper import PlaylistMapper

def test_spotify():
    print("🔧 Testing Spotify Integration...")
    
    # Test 1: Authentication
    print("\n1. Testing Authentication...")
    spotify = SpotifyClient()
    if spotify.authenticate():
        user = spotify.get_user_info()
        print(f"   ✅ Authenticated as: {user['display_name']}")
    else:
        print("   ❌ Authentication failed")
        return
    
    # Test 2: Search songs by emotion
    print("\n2. Testing Emotion-based Search...")
    for emotion in ['happy', 'sad', 'angry']:
        tracks = spotify.search_songs_by_emotion(emotion, limit=3)
        print(f"   {emotion.capitalize()}: Found {len(tracks)} tracks")
    
    # Test 3: Get recommendations
    print("\n3. Testing Recommendations...")
    for emotion in ['happy', 'sad', 'angry']:
        tracks = spotify.get_recommendations_by_emotion(emotion, limit=3)
        print(f"   {emotion.capitalize()}: Got {len(tracks)} recommendations")
    
    # Test 4: Create test playlist
    print("\n4. Testing Playlist Creation...")
    test_tracks = spotify.search_songs_by_emotion('happy', limit=5)
    if test_tracks:
        playlist = spotify.create_emotion_playlist('test_happy', test_tracks)
        if playlist:
            print(f"   ✅ Created playlist: {playlist['name']}")
            print(f"   🔗 URL: {playlist['external_urls']['spotify']}")
    
    print("\n✅ All Spotify tests completed!")

if __name__ == "__main__":
    test_spotify()