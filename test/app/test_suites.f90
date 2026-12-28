program test_suites
    !! test_suites BUILD CHAIN START RESULTS SUITE FOLDER [TEXT]
    !!
    !! Translates and runs the programs of a suite with ffc and compares them with gfortran. SUITE is `programs`, `gcc` or `lfortran`,
    !! FOLDER the place of its files. With TEXT only programs run whose name or last result contains it. TEXT can be several with | between them.
    use suites, only: test_suite
    implicit none
    call test_suite()
end program test_suites
