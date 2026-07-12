import yt_dlp
import os
import sys
from pathlib import Path
from yt_dlp.postprocessor import PostProcessor

# Add scripts directory to path to import factory module
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from factory import Manifest, ManifestRow, sha256_file


class ManifestRegisterPP(PostProcessor):
    def run(self, info):
        # info['filepath'] is the final path on disk after ffmpeg postprocessors
        filepath = info.get('filepath')
        if not filepath or not os.path.exists(filepath):
            return [], info

        try:
            final_path = Path(filepath).resolve()
            digest = sha256_file(final_path)
            manifest = Manifest()
            if manifest.has(digest):
                print(f"  [manifest] DUP — {final_path.name} already in manifest")
                return [], info

            # Prepare ManifestRow
            video_id = info.get('id', digest[:12])
            row = ManifestRow(
                id=video_id[:12],
                title=info.get('title', 'Unknown Title'),
                artist=info.get('uploader', info.get('artist', 'Unknown Artist')),
                source='youtube',
                url=info.get('webpage_url', f"https://www.youtube.com/watch?v={video_id}"),
                sha256=digest,
                path=str(final_path.relative_to(Path(__file__).resolve().parent)),
            )
            manifest.append(row)
            print(f"  [manifest] ADD — Registered {final_path.name} to manifest")
        except Exception as e:
            print(f"  [manifest] WARN — Failed to register {info.get('title', 'Unknown')}: {e}")

        return [], info


def auto_download_genre(search_query, max_tracks=20, output_folder="data/raw"):
    # Ensure output directory exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    ydl_opts = {
        'format': 'bestaudio/best',

        # Save tracks cleanly inside the specified folder, using ID to prevent collisions
        'outtmpl': f'{output_folder}/%(title)s-%(id)s.%(ext)s',

        # THE HISTORY ARCHIVE: Remembers unique IDs so they are never duplicated
        'download_archive': 'downloaded_history.txt',

        # BATCH LIMIT: Automatically stops once it hits your exact quota
        'max_downloads': max_tracks,

        'http_headers': {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                          '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        },

        # AUDIO CONVERSION PIPELINE
        'postprocessors': [
            {
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '320',  # Highest MP3 quality (320 kbps)
            },
            {
                'key': 'EmbedThumbnail',  # Injects cover art
            },
            {
                'key': 'FFmpegMetadata',  # Tags files with title and artist
            }
        ],
        'writethumbnail': True,
        'ignoreerrors': True,  # Skips dead videos or region locks seamlessly
    }

    # Query more items than requested (top 150) to give a large pool to skip history items
    search_keyword = f"ytsearch150:{search_query}"

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.add_post_processor(ManifestRegisterPP())
        print(f"\n🚀 Initializing pipeline for: '{search_query}'...")
        print(f"📦 Target quota: {max_tracks} new audio tracks.")
        try:
            ydl.download([search_keyword])
        except yt_dlp.utils.MaxDownloadsReached:
            print(f"\n[download] Quota limit of {max_tracks} tracks reached.")

        print(f"\n✅ Done! Tracks successfully saved inside the '{output_folder}' folder.\n")


if __name__ == "__main__":
    print("=" * 50)
    print("      🎵 INTERACTIVE MUSIC DOWNLOADER TOOL 🎵      ")
    print("=" * 50)

    # 1. Ask the user which category of songs to download
    query = input("👉 Enter the category/song name (e.g., 'bollywood hip hop', 'punjabi pop'): ").strip()

    if not query:
        print("❌ Error: Search query cannot be empty.")
        exit()

    # 2. Ask the user how many songs they want
    quota_input = input("👉 How many songs do you want to download? (Default: 20): ").strip()
    quota = int(quota_input) if quota_input.isdigit() else 20

    # Run the automated downloader directly to data/raw/
    auto_download_genre(search_query=query, max_tracks=quota, output_folder="data/raw")
