# reader4 

AI Reading Assistant ，fork from reader3（https://github.com/karpathy/reader3），add llm chat， bookmark，notes function，thanks reader3 and karpathy。


![reader3](reader3.png)

A lightweight, self-hosted EPUB reader that lets you read through EPUB books one chapter at a time. This makes it very easy to copy paste the contents of a chapter to an LLM, to read along. Basically - get epub books (e.g. [Project Gutenberg](https://www.gutenberg.org/) has many), open them up in this reader, copy paste text around to your favorite LLM, and read together and along.

This project was 90% vibe coded just to illustrate how one can very easily [read books together with LLMs](https://x.com/karpathy/status/1990577951671509438). I'm not going to support it in any way, it's provided here as is for other people's inspiration and I don't intend to improve it. Code is ephemeral now and libraries are over, ask your LLM to change it in whatever way you like.

## Usage

The project uses [uv](https://docs.astral.sh/uv/). So for example, download [Dracula EPUB3](https://www.gutenberg.org/ebooks/345) to this directory as `dracula.epub`, then:

```bash
uv run reader3.py dracula.epub
```

This creates the directory `dracula_data`, which registers the book to your local library. We can then run the server:

```bash
uv run server.py
```

And visit [localhost:8123](http://localhost:8123/) to see your current Library. You can easily add more books, or delete them from your library by deleting the folder. It's not supposed to be complicated or complex.

## LLM Chat Integration

The reader now includes a built-in LLM chat assistant that can discuss the book content with you.

### Setup

#### Using DeepSeek (Default)
The project now defaults to DeepSeek API, which is free and has excellent Chinese support.

1. **Get your DeepSeek API key**:
   - Visit [DeepSeek Platform](https://platform.deepseek.com/)
   - Create an account and get your API key

2. **Set your API key**:
   ```bash
   export LLM_API_KEY="your-deepseek-api-key-here"
   ```

3. **Default configuration** (already set):
   ```bash
   export LLM_API_BASE="https://api.deepseek.com"   # DeepSeek API endpoint
   export LLM_MODEL="deepseek-chat"                 # DeepSeek chat model
   export LLM_MAX_TOKENS="2000"                     # Response length limit
   ```

#### Using OpenAI or Other Providers
If you prefer to use OpenAI or other OpenAI-compatible APIs:

```bash
export LLM_API_BASE="https://api.openai.com/v1"    # OpenAI endpoint
export LLM_MODEL="gpt-3.5-turbo"                   # OpenAI model
export LLM_API_KEY="your-openai-api-key-here"
```

### Features

- **Context-aware chat**: The assistant knows which chapter you're reading
- **Conversation history**: Chat history is preserved per chapter
- **Toggle context**: Enable/disable chapter context in conversations
- **Responsive design**: Chat panel adapts to screen size

### Usage

1. Open a book from the library
2. Click the chat icon (or look for the chat panel on the right side)
3. Ask questions about the current chapter
4. The assistant will respond with analysis, explanations, and discussion

### API Endpoints

- `POST /api/chat` - Send a message to the LLM
- `GET /api/conversation/{conversation_id}` - Get conversation history
- `DELETE /api/conversation/{conversation_id}` - Clear conversation history

## License

MIT
