! Translates a C program into the language of A2. The input is an archive in the tar format with all files. The first one contains the
! commands, separated by spaces or lines: -I FOLDER, -D NAME or NAME=VALUE, -E for the preprocessor alone, -R for the
! intermediate representation, and the C files in their order.
program c_to_a2
  use buffers, only: buffer, open_buffer, put_byte_to
  use names, only: enter_name, put_name
  use c_words, only: words, open_words
  use c_files, only: text, file_count, file_first, file_last, read_archive, file_with_name
  use c_tokens, only: open_tokens, stop_with, stop_with_name
  use ir, only: open_code
  use ir_text, only: write_ir
  use a2_output, only: open_a2, write_a2, close_a2, a2_text
  use c_symbols, only: write_tentative, check_defined
  use c_data, only: constants, open_data
  use c_output, only: code
  use c_parser, only: open_parser, read_unit
  use c_preprocessor, only: open_preprocessor, add_folder, define_text, preprocess, tokens, token_count
  implicit none
  external :: put_byte
  integer :: first, last, command
  logical :: only_preprocess, only_represent
  type(buffer) :: out

  call open_words()
  call read_archive()
  call open_tokens()
  call open_preprocessor()
  call open_buffer(out, 100000)
  if (file_count == 0) call stop_with('no archive')
  call open_code(code)
  call open_data()
  call open_parser()
  call open_a2()
  only_preprocess = .false.
  only_represent = .false.
  last = file_first(1) - 1
  do
    call next_command()
    if (last < first) exit
    if (command == ichar('I')) then
      call next_command()
      call enter_name(words, text%c(first:last), command)
      call add_folder(command)
    end if
    if (command == ichar('E')) only_preprocess = .true.
    if (command == ichar('R')) only_represent = .true.
  end do
  last = file_first(1) - 1
  do
    call next_command()
    if (last < first) exit
    if (command == 0) then
      call translate()
    else if (command /= ichar('E') .and. command /= ichar('R')) then
      call next_command()
    end if
  end do
  if (.not. only_preprocess) then
    constants%count = 0
    call write_tentative(constants)
    code%count = 0
    call write_unit()
    if (.not. only_represent) then
      call check_defined()
      call close_a2()
    end if
  end if
  if (only_preprocess .or. only_represent) then
    call write_out(out)
  else
    call write_out(a2_text)
  end if

contains

  subroutine next_command()                          ! command: the letter behind -, 0 for a file
    first = last + 1
    do while (first <= file_last(1))
      if (ichar(text%c(first)) > 32) exit
      first = first + 1
    end do
    last = first - 1
    do while (last < file_last(1))
      if (ichar(text%c(last + 1)) <= 32) exit
      last = last + 1
    end do
    command = 0
    if (last < first) return
    if (text%c(first) == '-') command = ichar(text%c(last))
  end subroutine next_command

  subroutine define_all()
    integer :: old_first, old_last, i, name
    old_first = first
    old_last = last
    last = file_first(1) - 1
    do
      call next_command()
      if (last < first) exit
      if (command /= ichar('D')) cycle
      call next_command()
      i = first
      do while (i <= last)
        if (text%c(i) == '=') exit
        i = i + 1
      end do
      call enter_name(words, text%c(first:i - 1), name)
      if (i > last) call define_one(name)
      if (i <= last) call define_text(name, text%c(i + 1:last))
    end do
    first = old_first
    last = old_last
  end subroutine define_all

  subroutine define_one(name)
    integer, intent(in) :: name
    character(len=1) :: one(1)
    one(1) = '1'
    call define_text(name, one)
  end subroutine define_one

  subroutine translate()
    integer :: name, i
    call define_all()
    call enter_name(words, text%c(first:last), name)
    if (file_with_name(name) == 0) call stop_with_name('file not found:', name)
    call preprocess(file_with_name(name))
    if (only_preprocess) then
      do i = 1, token_count - 1
        call put_name(out, words, tokens(i)%value)
        call put_byte_to(out, 10)
      end do
    else
      constants%count = 0
      code%count = 0
      call read_unit()
      call write_unit()
    end if
  end subroutine translate

  subroutine write_unit()
    if (only_represent) then
      call write_ir(code, words, out)
      call write_ir(constants, words, out)
    else
      call write_a2(code, words)
      call write_a2(constants, words)
    end if
  end subroutine write_unit

  subroutine write_out(b)
    type(buffer), intent(in) :: b
    integer :: i
    do i = 1, b%length
      call put_byte(ichar(b%c(i)))
    end do
  end subroutine write_out

end program c_to_a2
