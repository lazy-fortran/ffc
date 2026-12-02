! fo: dispatcher
module ffc_case_test_session_include_compiler
    implicit none
    private
    public :: case_test_session_include_compiler
    interface
        subroutine case_test_session_include_compiler()
        end subroutine case_test_session_include_compiler
    end interface
end module ffc_case_test_session_include_compiler

subroutine case_test_session_include_compiler()
    use ffc_test_support, only: scratch_path
    ! Behavioural coverage for Fortran INCLUDE line expansion (F2018 6.4.2).
    ! Every case drives the ffc CLI on real files on disk and checks observable
    ! program output or the emitted diagnostic.
    implicit none
    save

    character(len=:), allocatable :: WORK
    logical :: ok

    WORK = scratch_path('ffc_include_test')

    print *, '=== direct session include compiler test ==='

    ok = .true.
    if (.not. check_source_relative()) ok = .false.
    if (.not. check_include_path_flag()) ok = .false.
    if (.not. check_nested_include()) ok = .false.
    if (.not. check_missing_include()) ok = .false.
    if (.not. check_include_cycle()) ok = .false.
    if (.not. check_bom_in_included_file()) ok = .false.
    if (.not. check_bom_in_including_file()) ok = .false.
    if (.not. check_bom_in_both_files()) ok = .false.
    if (.not. check_interior_bom_still_rejected()) ok = .false.
    if (.not. check_utf16le_included_file()) ok = .false.
    if (.not. check_utf16le_source_file()) ok = .false.
    if (.not. check_utf32le_source_file()) ok = .false.
    if (.not. ok) stop 1

    print *, 'PASS: include lines expand and report missing files and cycles'

contains

    logical function check_source_relative() result(ok)
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_file(WORK//'/value.inc', 'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: source-relative include output was ', &
                first_line(output)
            return
        end if
        ok = .true.
    end function check_source_relative

    logical function check_include_path_flag() result(ok)
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call execute_command_line('mkdir -p '//WORK//'/inc')
        call write_file(WORK//'/inc/value.inc', 'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '-I '//WORK//'/inc')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: -I include output was ', first_line(output)
            return
        end if
        ok = .true.
    end function check_include_path_flag

    logical function check_nested_include() result(ok)
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_file(WORK//'/inner.inc', 'integer, parameter :: v = 42')
        call write_file(WORK//'/outer.inc', &
                        "include 'inner.inc'"//new_line('a')// &
                        'integer, parameter :: w = v')
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'outer.inc'"//new_line('a')// &
                        "print '(I0)', w"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: nested include output was ', first_line(output)
            return
        end if
        ok = .true.
    end function check_nested_include

    logical function check_missing_include() result(ok)
        ok = .false.
        call reset_work()
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'absent.inc'"//new_line('a')// &
                        'end program main')
        ok = compile_fails_with(WORK//'/main.f90', '', &
                                'include file not found')
    end function check_missing_include

    logical function check_include_cycle() result(ok)
        ok = .false.
        call reset_work()
        call write_file(WORK//'/loop.inc', "include 'loop.inc'")
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'loop.inc'"//new_line('a')// &
                        'end program main')
        ok = compile_fails_with(WORK//'/main.f90', '', 'include cycle')
    end function check_include_cycle

    logical function compile_ok(source_path, extra_args) result(ok)
        character(len=*), intent(in) :: source_path
        character(len=*), intent(in) :: extra_args
        character(len=:), allocatable :: stderr_text
        integer :: exit_stat

        call run_ffc(source_path, extra_args, exit_stat, stderr_text)
        ok = exit_stat == 0
        if (.not. ok) then
            print *, 'FAIL: ffc rejected ', source_path
            print *, '  stderr: ', trim(stderr_text)
        end if
    end function compile_ok

    logical function compile_fails_with(source_path, extra_args, fragment) &
        result(ok)
        character(len=*), intent(in) :: source_path
        character(len=*), intent(in) :: extra_args
        character(len=*), intent(in) :: fragment
        character(len=:), allocatable :: stderr_text
        integer :: exit_stat

        ok = .false.
        call run_ffc(source_path, extra_args, exit_stat, stderr_text)
        if (exit_stat == 0) then
            print *, 'FAIL: expected failure for ', source_path
            return
        end if
        if (index(stderr_text, fragment) == 0) then
            print *, 'FAIL: diagnostic missing "'//fragment//'"'
            print *, '  stderr: ', trim(stderr_text)
            return
        end if
        ok = .true.
    end function compile_fails_with

    subroutine run_ffc(source_path, extra_args, exit_stat, stderr_text)
        character(len=*), intent(in) :: source_path
        character(len=*), intent(in) :: extra_args
        integer, intent(out) :: exit_stat
        character(len=:), allocatable, intent(out) :: stderr_text
        character(len=:), allocatable :: command
        integer :: cmd_stat

        command = "sh -c 'exe=$(ls -t build/*/app/ffc build/fo/bin/ffc "// &
                  '2>/dev/null | head -n 1); test -n "$exe" && "$exe" '// &
                  trim(extra_args)//' '//source_path//' -o '//WORK// &
                  '/prog > '//WORK//'/stdout 2> '//WORK//"/stderr'"
        exit_stat = -1
        call execute_command_line(command, exitstat=exit_stat, cmdstat=cmd_stat)
        stderr_text = read_text(WORK//'/stderr')
    end subroutine run_ffc

    subroutine run_exe(output)
        character(len=:), allocatable, intent(out) :: output
        integer :: exit_stat, cmd_stat

        call execute_command_line(WORK//'/prog > '//WORK//'/run.out', &
                                  exitstat=exit_stat, cmdstat=cmd_stat)
        output = read_text(WORK//'/run.out')
        if (exit_stat /= 0) print *, 'FAIL: program exited with ', exit_stat
    end subroutine run_exe

    subroutine reset_work()
        call execute_command_line('rm -rf '//WORK//' && mkdir -p '//WORK)
    end subroutine reset_work

    logical function check_bom_in_included_file() result(ok)
        ! A byte order mark is only meaningful at the start of a file. An
        ! included file's BOM must not be spliced into the middle of the
        ! expanded source, where it would be an invalid source character
        ! (gfortran.dg/bom_include.f90).
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_file(WORK//'/value.inc', &
                        utf8_bom()//'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: BOM-prefixed include output was ', &
                first_line(output)
            return
        end if
        ok = .true.
    end function check_bom_in_included_file

    logical function check_bom_in_including_file() result(ok)
        ! The outermost file keeps its own BOM: it is at the start of the
        ! source the frontend decodes, so it stays valid.
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_file(WORK//'/value.inc', 'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        utf8_bom()//'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: BOM-prefixed includer output was ', &
                first_line(output)
            return
        end if
        ok = .true.
    end function check_bom_in_including_file

    logical function check_bom_in_both_files() result(ok)
        ! Both ends carrying a BOM is the combination of the two cases above.
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_file(WORK//'/value.inc', &
                        utf8_bom()//'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        utf8_bom()//'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: BOM at both ends produced ', first_line(output)
            return
        end if
        ok = .true.
    end function check_bom_in_both_files

    logical function check_interior_bom_still_rejected() result(ok)
        ! Only a BOM at a file boundary is removed. One sitting in the middle
        ! of a file is not a byte order mark at all, and stays an invalid
        ! source character (gfortran.dg/bom_error.f90).
        ok = .false.
        call reset_work()
        call write_file(WORK//'/value.inc', 'integer, parameter :: v = 42')
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        utf8_bom()//"print '(I0)', v"//new_line('a')// &
                        'end program main')
        ok = compile_fails_with(WORK//'/main.f90', '', 'Invalid character')
    end function check_interior_bom_still_rejected

    function utf8_bom() result(bom)
        character(len=3) :: bom

        bom = achar(239)//achar(187)//achar(191)
    end function utf8_bom

    logical function check_utf16le_included_file() result(ok)
        ! A UTF-16 BOM selects a wide encoding of the payload, so the included
        ! file needs decoding and not merely stripping. The frontend's decoder
        ! does both, which is why expansion calls it rather than matching bytes
        ! itself.
        character(len=:), allocatable :: output
        character(len=*), parameter :: decl = 'integer, parameter :: v = 42'
        character(len=:), allocatable :: wide
        integer :: i

        ok = .false.
        call reset_work()
        wide = achar(255)//achar(254)
        do i = 1, len(decl)
            wide = wide//decl(i:i)//achar(0)
        end do
        call write_bytes(WORK//'/value.inc', wide)
        call write_file(WORK//'/main.f90', &
                        'program main'//new_line('a')// &
                        'implicit none'//new_line('a')// &
                        "include 'value.inc'"//new_line('a')// &
                        "print '(I0)', v"//new_line('a')// &
                        'end program main')
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: UTF-16LE include output was ', first_line(output)
            return
        end if
        ok = .true.
    end function check_utf16le_included_file

    logical function check_utf16le_source_file() result(ok)
        ! The compiled file itself may carry a UTF-16LE BOM
        ! (gfortran.dg/bom_UTF16-LE.f90). Its wide line terminator leaves a
        ! trailing zero byte after the final newline, so expansion must hand
        ! the frontend the file's bytes unchanged rather than terminating that
        ! remainder with a newline of its own.
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_bytes(WORK//'/main.f90', &
                         achar(255)//achar(254)//widen(plain_source(), 2))
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: UTF-16LE source output was ', first_line(output)
            return
        end if
        ok = .true.
    end function check_utf16le_source_file

    logical function check_utf32le_source_file() result(ok)
        ! Same for a UTF-32LE BOM (gfortran.dg/bom_UTF-32.f90), where three
        ! zero bytes trail the final newline.
        character(len=:), allocatable :: output

        ok = .false.
        call reset_work()
        call write_bytes(WORK//'/main.f90', &
                         achar(255)//achar(254)//achar(0)//achar(0)// &
                         widen(plain_source(), 4))
        if (.not. compile_ok(WORK//'/main.f90', '')) return
        call run_exe(output)
        if (first_line(output) /= '42') then
            print *, 'FAIL: UTF-32LE source output was ', first_line(output)
            return
        end if
        ok = .true.
    end function check_utf32le_source_file

    function plain_source() result(text)
        character(len=:), allocatable :: text

        text = 'program main'//new_line('a')// &
               'implicit none'//new_line('a')// &
               "print '(I0)', 42"//new_line('a')// &
               'end program main'//new_line('a')
    end function plain_source

    ! Little-endian wide encoding of ASCII text: each character followed by
    ! width-1 zero bytes.
    function widen(text, width) result(wide)
        character(len=*), intent(in) :: text
        integer, intent(in) :: width
        character(len=:), allocatable :: wide
        integer :: i, j

        allocate (character(len=len(text)*width) :: wide)
        do i = 1, len(text)
            wide((i - 1)*width + 1:(i - 1)*width + 1) = text(i:i)
            do j = 2, width
                wide((i - 1)*width + j:(i - 1)*width + j) = achar(0)
            end do
        end do
    end function widen

    subroutine write_bytes(path, contents)
        ! Writes exactly the given bytes, with no record terminator, so a
        ! wide-encoded file keeps the byte count its decoder requires.
        character(len=*), intent(in) :: path
        character(len=*), intent(in) :: contents
        integer :: unit, io_stat

        open (newunit=unit, file=path, status='replace', action='write', &
              access='stream', form='unformatted', iostat=io_stat)
        if (io_stat /= 0) then
            print *, 'FAIL: cannot write ', path
            return
        end if
        write (unit) contents
        close (unit)
    end subroutine write_bytes

    subroutine write_file(path, contents)
        character(len=*), intent(in) :: path
        character(len=*), intent(in) :: contents
        integer :: unit, io_stat

        open (newunit=unit, file=path, status='replace', action='write', &
              iostat=io_stat)
        if (io_stat /= 0) then
            print *, 'FAIL: cannot write ', path
            return
        end if
        write (unit, '(A)') contents
        close (unit)
    end subroutine write_file

    function first_line(text) result(line)
        character(len=*), intent(in) :: text
        character(len=:), allocatable :: line
        integer :: nl

        nl = index(text, new_line('a'))
        if (nl > 0) then
            line = trim(text(:nl - 1))
        else
            line = trim(text)
        end if
    end function first_line

    function read_text(path) result(text)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: text
        character(len=1024) :: line
        integer :: unit, io_stat

        text = ''
        open (newunit=unit, file=path, status='old', action='read', &
              iostat=io_stat)
        if (io_stat /= 0) return
        do
            read (unit, '(A)', iostat=io_stat) line
            if (io_stat /= 0) exit
            text = text//trim(line)//new_line('a')
        end do
        close (unit)
    end function read_text

end subroutine case_test_session_include_compiler
