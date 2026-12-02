! fo: dispatcher
module ffc_case_test_cli_link_objects
    implicit none
    private
    public :: case_test_cli_link_objects
    interface
        subroutine case_test_cli_link_objects()
        end subroutine case_test_cli_link_objects
    end interface
end module ffc_case_test_cli_link_objects

subroutine case_test_cli_link_objects()
    ! `ffc a.o b.o m.o -o prog` links separately compiled objects without a
    ! source file, as gfortran does, and the program runs with the runtime.
    use ffc_test_support, only: scratch_path
    implicit none
    save

    character(len=:), allocatable :: dir, ffc, out
    integer :: status

    dir = scratch_path('ffc_cli_link_objects')
    call execute_command_line('rm -rf '//dir//' && mkdir -p '//dir)
    ffc = '"$f"'


    call write_text(dir//'/ma.f90', &
        'module ma'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  integer, parameter :: n = 4'//new_line('a')// &
        'contains'//new_line('a')// &
        '  integer function triple(x)'//new_line('a')// &
        '    integer, intent(in) :: x'//new_line('a')// &
        '    triple = 3*x'//new_line('a')// &
        '  end function triple'//new_line('a')// &
        'end module ma')
    call write_text(dir//'/main.f90', &
        'program main'//new_line('a')// &
        '  use ma'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  print *, triple(n) + 1'//new_line('a')// &
        'end program main')

    call run('cd '//dir//' && '//ffc//' -c ma.f90 -o ma.o && '//ffc// &
        ' -c main.f90 -o main.o && '//ffc//' ma.o main.o -o prog && '// &
        './prog > prog.out', status)
    if (status /= 0) then
        print *, 'FAIL: compile, link or run of objects failed, status', status
        stop 1
    end if
    out = first_line(dir//'/prog.out')
    if (index(out, '13') == 0) then
        print *, 'FAIL: linked program printed: ', out
        stop 1
    end if

    ! -c needs a source to compile, objects alone give nothing to emit.
    call run('cd '//dir//' && '//ffc//' -c ma.o -o x.o', status)
    if (status == 0) then
        print *, 'FAIL: -c with only object inputs was accepted'
        stop 1
    end if

    call execute_command_line('rm -rf '//dir)
    print *, 'PASS: object-only inputs link into a running program'

contains

    subroutine write_text(path, text)
        character(len=*), intent(in) :: path, text
        integer :: unit

        open (newunit=unit, file=path, status='replace', action='write')
        write (unit, '(A)') text
        close (unit)
    end subroutine write_text

    function first_line(path) result(line)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: line
        character(len=256) :: buffer
        integer :: unit, ios

        line = ''
        open (newunit=unit, file=path, status='old', action='read', iostat=ios)
        if (ios /= 0) return
        read (unit, '(A)', iostat=ios) buffer
        close (unit)
        if (ios == 0) line = trim(buffer)
    end function first_line

    subroutine run(command, status)
        character(len=*), intent(in) :: command
        integer, intent(out) :: status
        integer :: cmd_stat

        call execute_command_line("sh -c 'f=$(ls -t $PWD/build/*/app/ffc "// &
            "$PWD/build/fo/bin/ffc 2>/dev/null | head -n 1); "//command// &
            "' > /dev/null 2>&1", &
            exitstat=status, cmdstat=cmd_stat)
        if (cmd_stat /= 0) status = -1
    end subroutine run

end subroutine case_test_cli_link_objects
