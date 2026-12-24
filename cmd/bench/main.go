// Command bench measures what each step of the matcher contributes.
//
//	bench prepare   choose held-out patches, write the reduced codebook and the target sounds
//	bench run       match the targets with one or more pipeline variants, logging every step
//	bench report    compare variants from the log
//
// Targets are never averaged across tiers: "patch" and "rough" are DX7 patches missing from the
// codebook, "real" are recordings that no DX7 patch may be able to reproduce.
package main

import (
	"fmt"
	"os"
)

const (
	benchDir = "bench"      // tracked: the choice of targets
	workDir  = "bench/work" // ignored: everything prepare derives from it
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch args := os.Args[2:]; os.Args[1] {
	case "prepare":
		err = prepare(args)
	case "run":
		err = run(args)
	case "report":
		err = report(args)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "bench:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "Usage: bench prepare|run|report [flags]   (bench <command> -h for flags)")
	os.Exit(2)
}
