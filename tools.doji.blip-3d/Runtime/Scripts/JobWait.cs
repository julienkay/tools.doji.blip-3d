using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Unity.Jobs;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// How a step on the CPU waits for its jobs: it blocks the main thread, or lets frames go on until the job is done.
    /// </summary>
    /// <remarks>
    /// A step that lets frames go on takes longer than four frames, so its buffers must be persistent. It blocks the main
    /// thread for a few milliseconds of each frame, so that a step of many short jobs does not take a frame for each job.
    /// </remarks>
    internal readonly struct JobWait {

        private const int MaxBlockedMilliseconds = 8;

        private readonly bool _blocking;
        private readonly CancellationToken _cancellation;

        /// <summary>The time since the last frame that a wait let go on.</summary>
        private readonly Stopwatch _sinceFrame;

        private JobWait(bool blocking, CancellationToken cancellation) {
            _blocking = blocking;
            _cancellation = cancellation;
            _sinceFrame = blocking ? null : Stopwatch.StartNew();
        }

        /// <summary>Completes each job at once, so that the task of the step is complete when its method returns.</summary>
        public static JobWait Blocking => new(true, default);

        public static JobWait Frames(CancellationToken cancellation) => new(false, cancellation);

        /// <summary>Whether the wait completes each job at once.</summary>
        public bool IsBlocking => _blocking;

        /// <summary>Waits for the job. It never throws for a cancellation, because the caller still owns the buffers of
        /// the job and its result.</summary>
        public async Task For(JobHandle job) {
            if (!_blocking) {
                JobHandle.ScheduleBatchedJobs();
                while (!job.IsCompleted) {
                    if (_sinceFrame.ElapsedMilliseconds < MaxBlockedMilliseconds) {
                        Thread.Yield();
                        continue;
                    }
                    await Task.Yield();
                    _sinceFrame.Restart();
                }
            }
            job.Complete();
        }

        /// <summary>For the points of a step where it owns nothing that would leak.</summary>
        public void ThrowIfCancelled() => _cancellation.ThrowIfCancellationRequested();
    }
}
