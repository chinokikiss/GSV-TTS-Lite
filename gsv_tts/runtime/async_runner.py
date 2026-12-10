import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Literal


class AsyncTTS:
    async def aclose(self):
        """Wait for and release the instance-owned async executor, if enabled."""
        executor = getattr(self, "_async_executor", None)
        if executor is not None:
            self._async_executor = None
            self._async_executor_workers = None
            await asyncio.to_thread(executor.shutdown, wait=True)

    async def infer_async(
        self,
        spk_audio_path: str | dict,
        prompt_audio_path: str,
        prompt_audio_text: str,
        text: str,
        text_language: Literal["auto", "ja", "zh", "en"] = "auto",
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        return_subtitles: bool = False,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        gpt_model: str = None,
        sovits_model: str = None,
        executor: ThreadPoolExecutor = None,
    ):
        """
        Asynchronous version of the infer method, designed for concurrent request handling in a server environment.

        Args:
            Parameters are identical to the 'infer' method.
            executor: Optional ThreadPoolExecutor. If not provided, the default executor will be used.

        Returns:
            AudioClip: Same return type as the 'infer' method.
        """
        loop = asyncio.get_running_loop()
        if executor is None:
            executor = getattr(self, "_async_executor", None)

        def _infer_with_lock():
            with self._infer_lock:
                return self.infer(
                    spk_audio_path=spk_audio_path,
                    prompt_audio_path=prompt_audio_path,
                    prompt_audio_text=prompt_audio_text,
                    text=text,
                    text_language=text_language,
                    prompt_language=prompt_language,
                    return_subtitles=return_subtitles,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                    speed=speed,
                    gpt_model=gpt_model,
                    sovits_model=sovits_model,
                )

        return await loop.run_in_executor(executor, _infer_with_lock)

    async def arun(self, *args, **kwargs):
        """Convenience alias for infer_async()."""
        return await self.infer_async(*args, **kwargs)

    async def infer_stream_async(
        self,
        spk_audio_path: str | dict,
        prompt_audio_path: str,
        prompt_audio_text: str,
        text: str,
        text_language: Literal["auto", "ja", "zh", "en"] = "auto",
        prompt_language: Literal["auto", "ja", "zh", "en"] = "auto",
        return_subtitles: bool = False,
        is_cut_text: bool = True,
        cut_minlen: int = 10,
        cut_mute: int = 0.4,
        cut_mute_scale_map: dict = {"…": 2.0, ".": 1.5, "。": 1.5, "?": 1.5, "？": 1.5, "!": 1.5, "！": 1.5, ",": 1.0, "，": 1.0, ":": 1.0, "：": 1.0, ";": 1.0, "；": 1.0, "~": 1.0, "、": 0.8, "・": 0.8},
        stream_mode: Literal["token", "sentence"] = "token",
        stream_chunk: int = 25,
        overlap_len: int = 5,
        boost_first_chunk: bool = True,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        gpt_model: str = None,
        sovits_model: str = None,
        debug: bool = True,
        executor: ThreadPoolExecutor = None,
    ):
        """
        Asynchronous version of the infer_stream method, allowing streaming results
        to be yielded in an async context.

        Args:
            Parameters are identical to the 'infer_stream' method.
            executor: Optional ThreadPoolExecutor. If not provided, the default executor will be used.

        Returns:
            AudioClip: Same return type as the 'infer_stream' method.
        """
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        if executor is None:
            executor = getattr(self, "_async_executor", None)

        def _enqueue(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def _stream_wrapper():
            try:
                with self._infer_lock:
                    for chunk in self.infer_stream(
                        spk_audio_path=spk_audio_path,
                        prompt_audio_path=prompt_audio_path,
                        prompt_audio_text=prompt_audio_text,
                        text=text,
                        text_language=text_language,
                        prompt_language=prompt_language,
                        return_subtitles=return_subtitles,
                        is_cut_text=is_cut_text,
                        cut_minlen=cut_minlen,
                        cut_mute=cut_mute,
                        cut_mute_scale_map=cut_mute_scale_map,
                        stream_mode=stream_mode,
                        stream_chunk=stream_chunk,
                        overlap_len=overlap_len,
                        boost_first_chunk=boost_first_chunk,
                        top_k=top_k,
                        top_p=top_p,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        noise_scale=noise_scale,
                        speed=speed,
                        gpt_model=gpt_model,
                        sovits_model=sovits_model,
                        debug=debug
                    ):
                        _enqueue((True, chunk))
            except BaseException as exc:
                _enqueue((False, exc))
            finally:
                _enqueue((True, None))

        loop.run_in_executor(executor, _stream_wrapper)

        while True:
            success, item = await queue.get()
            if not success:
                raise item
            if item is None:
                break
            yield item

    async def infer_batched_async(
        self,
        spk_audio_paths: str | dict | list[str | dict],
        prompt_audio_paths: str | list[str],
        prompt_audio_texts: str | list[str],
        texts: str | list[str],
        text_languages: Literal["auto", "ja", "zh", "en"] | list[str] = "auto",
        prompt_languages: Literal["auto", "ja", "zh", "en"] | list[str] = "auto",
        return_subtitles: bool = False,
        is_cut_text: bool = True,
        cut_minlen: int = 10,
        cut_mute: int = 0.4,
        cut_mute_scale_map: dict = {"…": 2.0, ".": 1.5, "。": 1.5, "?": 1.5, "？": 1.5, "!": 1.5, "！": 1.5, ",": 1.0, "，": 1.0, ":": 1.0, "：": 1.0, ";": 1.0, "；": 1.0, "~": 1.0, "、": 0.8, "・": 0.8},
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        bert_batch_size: int = 20,
        sovits_batch_size: int = 10,
        gpt_model: str = None,
        sovits_model: str = None,
        executor: ThreadPoolExecutor = None,
    ):
        """
        Asynchronous version of the infer_batched method, designed for concurrent batch request processing in a server environment.

        Args:
            Parameters are identical to the 'infer_batched' method.
            executor: Optional ThreadPoolExecutor. If not provided, the default executor will be used.

        Returns:
            list[AudioClip]: Same return type as the 'infer_batched' method.
        """
        loop = asyncio.get_running_loop()
        if executor is None:
            executor = getattr(self, "_async_executor", None)

        def _infer_batched_with_lock():
            with self._infer_lock:
                return self.infer_batched(
                    spk_audio_paths=spk_audio_paths,
                    prompt_audio_paths=prompt_audio_paths,
                    prompt_audio_texts=prompt_audio_texts,
                    texts=texts,
                    text_languages=text_languages,
                    prompt_languages=prompt_languages,
                    return_subtitles=return_subtitles,
                    is_cut_text=is_cut_text,
                    cut_minlen=cut_minlen,
                    cut_mute=cut_mute,
                    cut_mute_scale_map=cut_mute_scale_map,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                    speed=speed,
                    bert_batch_size=bert_batch_size,
                    sovits_batch_size=sovits_batch_size,
                    gpt_model=gpt_model,
                    sovits_model=sovits_model,
                )

        return await loop.run_in_executor(executor, _infer_batched_with_lock)
