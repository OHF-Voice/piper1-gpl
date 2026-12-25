#ifndef PIPER_PROCESS_HPP
#define PIPER_PROCESS_HPP

#include "main_utils.hpp"
#include "piper.h"

// Synthesis options for a run: the voice's own defaults, overridden by the
// options given on the command line.
piper_synthesize_options getSynthesizeOptions(const piper::RunConfig &runConfig,
                                              piper_synthesizer *piper);

void processInputStream(piper::RunConfig &runConfig, piper_synthesizer *piper,
                        piper_synthesize_options *options);

#endif // PIPER_PROCESS_HPP
