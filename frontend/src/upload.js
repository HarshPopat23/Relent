/** Upload one file and report progress. fetch() cannot report upload progress. */
export function uploadVideo(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const form = new FormData();
    form.append('file', file);
    request.open('POST', url);
    request.responseType = 'json';
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100));
    };
    request.upload.onload = () => onProgress(100);
    request.onload = () => {
      const data = request.response;
      if (request.status >= 200 && request.status < 300 && data) resolve(data);
      else reject(new Error(data?.error || 'Failed to process video.'));
    };
    request.onerror = () => reject(new Error('Upload failed. Check that Relent is still running.'));
    request.send(form);
  });
}
