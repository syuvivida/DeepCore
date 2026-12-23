# Condor version of phase2_DeepCorePrepareInput.py: one job per step3 file.
#   cmsRun phase2_DeepCorePrepareInput_condor.py jobs=jobs.json job=0 maxEvents=5
# step3 = primary input, matching step1 file(s) = secondary input, both read from jobs.json (made by make_jobs.py).
import json
from FWCore.ParameterSet.VarParsing import VarParsing
opt = VarParsing()
opt.register('jobs', 'jobs.json', VarParsing.multiplicity.singleton, VarParsing.varType.string, 'job list')
opt.register('job', 0, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'job index in the list')
opt.register('maxEvents', -1, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'events to run (-1 = all)')
opt.register('threads', 2, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'number of threads')
opt.register('out', 'Ntuplizer_step1.root', VarParsing.multiplicity.singleton, VarParsing.varType.string, 'output file')
opt.parseArguments()
with open(opt.jobs) as f:
    thisJob = json.load(f)[opt.job]

import FWCore.ParameterSet.Config as cms

from Configuration.Eras.Era_Phase2C26I13M9_cff import Phase2C26I13M9
process = cms.Process('TRAINING', Phase2C26I13M9)

process.load("FWCore.MessageService.MessageLogger_cfi")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
process.load('Configuration.StandardSequences.Services_cff')
process.load('SimGeneral.HepPDTESSource.pythiapdt_cfi')
process.load('Configuration.EventContent.EventContent_cff')
process.load('Configuration.Geometry.GeometryExtendedRun4D128Reco_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')


from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag,'auto:phase2_realistic_T35','')

process.load('SimGeneral.MixingModule.mixNoPU_cfi')
process.load('Configuration.StandardSequences.Digi_cff')
process.load('Configuration.StandardSequences.SimL1Emulator_cff')
process.load('Configuration.StandardSequences.DigiToRaw_cff')
process.load('Configuration.StandardSequences.EndOfProcess_cff')
process.load('Configuration.StandardSequences.RawToDigi_cff')
process.load('Configuration.StandardSequences.L1Reco_cff')
process.load('Configuration.StandardSequences.Reconstruction_cff')

process.maxEvents = cms.untracked.PSet(
    input = cms.untracked.int32(opt.maxEvents)
)

# Input source
process.source = cms.Source("PoolSource",
    dropDescendantsOfDroppedBranches = cms.untracked.bool(False),
    fileNames = cms.untracked.vstring(thisJob['step3']),
    secondaryFileNames = cms.untracked.vstring(thisJob['step1'])
)

process.options = cms.untracked.PSet(
   allowUnscheduled = cms.untracked.bool(True),
   numberOfThreads = cms.untracked.uint32(opt.threads),
   numberOfStreams = cms.untracked.uint32(1),
   wantSummary = cms.untracked.bool(True)
)


process.RECOSIMoutput = cms.OutputModule("PoolOutputModule",
    dataset = cms.untracked.PSet(
        dataTier = cms.untracked.string('GEN-SIM-RECO'),
        filterName = cms.untracked.string('')
    ),
    fileName = cms.untracked.string('file:' + opt.out),
    outputCommands = cms.untracked.vstring(["drop *"]),
    splitLevel = cms.untracked.int32(0)
)

process.RECOSIMoutput.outputCommands.append("keep SimTracks_g4SimHits_*_*")
process.RECOSIMoutput.outputCommands.append("keep SimVertexs_g4SimHits_*_*")
process.RECOSIMoutput.outputCommands.append("keep PSimHits_g4SimHits_*_*")
process.RECOSIMoutput.outputCommands.append("keep *_ak4CaloJets_*_*")
process.RECOSIMoutput.outputCommands.append("keep *_offlinePrimaryVertices_*_*")
process.RECOSIMoutput.outputCommands.append("keep *_*iPixelCluster*_*_*")
process.RECOSIMoutput.outputCommands.append("keep *_simSiPixelDigis_*_*")


# Other statements
process.mix.digitizers = cms.PSet(process.theDigitizersValid)

# Different random numbers (pixel noise etc.) in every job, reproducible when a job is rerun
process.RandomNumberGeneratorService.mix.initialSeed = 12345 + thisJob['seed']

# Path and EndPath definitions
process.digitisation_step = cms.Path(process.pdigi_valid)
process.L1simulation_step = cms.Path(process.SimL1Emulator)
process.digi2raw_step = cms.Path(process.DigiToRaw)
process.raw2digi_step = cms.Path(process.RawToDigi)
process.reconstruction_step = cms.Path(process.localreco)
process.RECOSIMoutput_step = cms.EndPath(process.RECOSIMoutput)
process.endjob_step = cms.EndPath(process.endOfProcess)
process.FEVTDEBUGHLToutput_step = cms.EndPath(process.RECOSIMoutput)

# Schedule definition
process.schedule = cms.Schedule(process.digitisation_step,process.L1simulation_step,process.digi2raw_step)
process.schedule.extend([process.raw2digi_step,process.reconstruction_step])
process.schedule.extend([process.endjob_step,process.FEVTDEBUGHLToutput_step])
