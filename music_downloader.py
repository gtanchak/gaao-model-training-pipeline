import yt_dlp
import os


def auto_download_genre(search_query, max_tracks=20, output_folder="downloads"):
    # Ensure output directory exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    ydl_opts = {
        'format': 'bestaudio/best',

        # Save tracks cleanly inside the specified folder
        'outtmpl': f'{output_folder}/%(title)s.%(ext)s',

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
                'key': 'FFmpegEmbedThumbnail',  # Injects cover art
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
        print(f"\n🚀 Initializing pipeline for: '{search_query}'...")
        print(f"📦 Target quota: {max_tracks} new audio tracks.")
        ydl.download([search_keyword])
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

    # 3. Folder is auto-named from the category (spaces replaced with underscores)
    folder = query.lower().replace(" ", "_")

    # Run the automated downloader with the user's inputs
    auto_download_genre(search_query=query, max_tracks=quota, output_folder=folder)
